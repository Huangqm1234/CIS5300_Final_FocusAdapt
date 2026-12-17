from copy import deepcopy
import inspect
import json
from pathlib import Path
import re
import tempfile
from types import SimpleNamespace
import unittest
from scripts import pure_strong_v2 as pure, pure_strong as v1, simple_baseline as simple
from scripts import run_pure_strong_v2 as study, budget_scaling as old, score
from tests.test_strong_baseline import Tokenizer, FakeGenerator, article, requests, answer


class PureV2Tests(unittest.TestCase):
    def test_exact_frozen_prompt(self):
        blocks=(study.PROJECT/'request.md').read_text().split('~~~text\n')
        self.assertEqual(pure.SYSTEM_PROMPT,blocks[1].split('\n~~~')[0])
        self.assertEqual(pure.USER_TEMPLATE,blocks[2].split('\n~~~')[0])
        self.assertEqual(pure.METHOD,'pure-strong-v2')
        self.assertNotEqual(pure.METHOD,v1.METHOD)
        self.assertNotEqual(simple.digest((pure.SYSTEM_PROMPT+'\n'+pure.USER_TEMPLATE).encode()),
                            simple.digest((v1.SYSTEM_PROMPT+'\n'+v1.USER_TEMPLATE).encode()))

    def test_all_composed_prompts_have_semantics_without_local_limits_or_gold(self):
        forbidden=r'briefly|one short section|one sentence|short background|two sentences|word limit|per.topic (?:token|proportion)|body token|section target'
        docs=[]
        for split,count in [('train',448),('dev',64),('test',128)]:
            articles,rows=simple.load_inputs(study.DERIVED,split)
            original_articles,original=simple.load_inputs(study.DATA,split)
            self.assertEqual(articles,original_articles)
            self.assertEqual(rows,study.derive_requests(original))
            self.assertEqual(len(rows),count)
            docs.append(set(articles))
            for q in rows:
                a=articles[q['doc_id']]
                q=deepcopy(q); q.update(user_request='LEAK briefly one short section',answer_format='LEAK')
                a=deepcopy(a); a.update(facts='SECRET_GOLD',is_essential='SECRET_GOLD',evidence='SECRET_GOLD')
                messages=pure.build_messages(q,a)
                full='\n'.join(m['content'] for m in messages)
                self.assertNotIn('LEAK',full); self.assertNotIn('SECRET_GOLD',full)
                for topic in a['topics']: self.assertIn(topic['text'],full)
                no_source=deepcopy(a)
                for topic in no_source['topics']: topic['text']='SOURCE'
                content='\n'.join(m['content'] for m in pure.build_messages(q,no_source))
                self.assertIsNone(re.search(forbidden,content,re.I))
                self.assertIn('Cover all required topics.',content)
                self.assertIn('preserve essential information from each topic',content)
                self.assertIn('while preserving essential information about every other required topic.',content)
                focus=next(t['label'] for t in a['topics'] if t['topic_id']==q['focus_topic_id'])
                self.assertIn('Pay special attention to '+focus,content)
                self.assertIn(f"{q['budget_tokens']} Qwen tokens, including all headings and separators.",content)
                headings='\n'.join('### '+t['label'] for t in a['topics'])
                self.assertIn('Required topics (in source order):\n'+headings,content)
        self.assertFalse(docs[0]&docs[1] or docs[0]&docs[2] or docs[1]&docs[2])

    def generate(self,text=None,fill_cap=False,budget=150):
        tok=Tokenizer();tok.eos_token_id=0
        g=FakeGenerator(text,fill_cap)
        g.model=SimpleNamespace(generation_config=SimpleNamespace(eos_token_id=[0]))
        q=requests()[0];q['budget_tokens']=budget
        r=pure.generate_request(q,article(),tok,g,'fingerprint')
        return r,q,tok,g

    def test_one_call_cap_and_exact_stream_all_budgets(self):
        for b in study.BUDGETS:
            text='\n'+answer()+'\n  '
            r,q,tok,g=self.generate(text,budget=b)
            self.assertEqual(len(g.calls),1);self.assertEqual(g.calls[0][1],b-3)
            self.assertEqual(r['generated_text'],text)
            self.assertEqual(r['generation_metadata']['actual_output_tokens'],len(tok.encode(text)))
            self.assertEqual(r['generation_metadata']['finish_reason'],'eos')
            pure.validate_record(r,q,article(),tok,'fingerprint')
            for field in ('generated_text','topic_sections','parser_diagnostics'):
                bad=deepcopy(r);bad[field]='tamper'
                with self.assertRaises((ValueError,TypeError)): pure.validate_record(bad,q,article(),tok,'fingerprint')
            with self.assertRaises(ValueError): pure.validate_record(r,q,article(),tok,'other')

    def test_no_repair_and_complete_diagnostics(self):
        r,q,tok,g=self.generate(fill_cap=True)
        self.assertEqual(r['generated_text'],'x'*147)
        self.assertEqual(r['topic_sections'],{})
        self.assertEqual(r['generation_metadata']['finish_reason'],'generation_cap')
        self.assertEqual(len(g.calls),1)
        for text,key in [('', 'missing_topic_ids'),('### Topic 0\n','empty_body_topic_ids'),
                         ('### Topic 1\nB.\n### Topic 0\nA.','out_of_order'),
                         ('## Topic 0\nA.','extra_headings'),
                         ('### Topic 0\nA.\n### Topic 0\nB.','duplicate_heading_ids')]:
            r,_,_,g=self.generate(text)
            self.assertEqual(r['generated_text'],text)
            self.assertTrue(r['parser_diagnostics'][key]);self.assertEqual(len(g.calls),1)
        with self.assertRaises(ValueError): self.generate('x'*151)

    def test_crash_resume_rejects_foreign_prefix_and_fingerprint(self):
        r,q,tok,_=self.generate()
        with tempfile.TemporaryDirectory() as tmp:
            out=Path(tmp)/'predictions.jsonl'
            out.write_text(json.dumps(r)+'\n')
            meta={'identity':{'v':2},'run_fingerprint':'fingerprint'}
            out.with_suffix('.jsonl.meta.json').write_text(json.dumps(meta))
            self.assertEqual(study.read_resume(out,{'v':2},'fingerprint',[q],{q['doc_id']:article()},tok)[0],[r])
            with self.assertRaises(ValueError): study.read_resume(out,{'v':1},'fingerprint',[q],{},tok)
            with self.assertRaises(ValueError): study.read_resume(out,{'v':2},'fingerprint',[],{},tok)

    def test_historical_implementation_and_eleven_metrics_unchanged(self):
        protocol=json.loads((old.ROOT/'protocol_v1.json').read_text())
        for name in ('scripts/pure_strong.py','scripts/simple_baseline.py','scripts/strong_baseline.py',
                     'scripts/budget_scaling.py','scripts/score.py','scripts/essential_metrics.py','scripts/token_budget.py'):
            self.assertEqual(study.sha(study.PROJECT/name),protocol['code_sha256'][name])
        self.assertEqual(len(old.METRICS),11)
        self.assertEqual(list(old.METRICS),protocol['metrics'])
        self.assertNotEqual(study.ROOT,old.ROOT)
        self.assertNotIn('facts',inspect.getsource(pure.build_messages))
        self.assertNotIn('facts',inspect.getsource(pure.generate_request))


if __name__=='__main__': unittest.main()
