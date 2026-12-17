from copy import deepcopy
import json
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from scripts import budget_requests as data, budget_scaling as study, pure_strong as pure
from scripts import simple_baseline as simple, score
from tests.test_strong_baseline import Tokenizer, FakeGenerator, article, requests, answer


class BudgetStudyTests(unittest.TestCase):
    def test_originals_and_new_budget_only_changes(self):
        docs=[]
        for split,count in [('train',448),('dev',64),('test',128)]:
            articles,original=simple.load_inputs(study.DATA,split)
            docs.append(set(articles))
            before=deepcopy(original)
            rows=data.derive_requests(original)
            self.assertEqual(original,before)
            self.assertEqual(len(rows),count)
            self.assertEqual(len({r['request_id'] for r in rows}),count)
            self.assertEqual([r for r in rows if r['budget_tokens'] in (150,250)],original)
            lookup={r['request_id']:r for r in original}
            for r in rows:
                if r['budget_tokens'] in (300,500):
                    back=deepcopy(r); b=r['budget_tokens']
                    back['budget_tokens']=150
                    for k in ('request_id','pair_id'): back[k]=back[k].replace(f'_b{b}_','_b150_')
                    back['user_request']=back['user_request'].replace(f'Use at most {b} model tokens in total','Use at most 150 model tokens in total')
                    self.assertEqual(back,lookup[back['request_id']])
            for b in data.BUDGETS:
                selected=simple.select_pairs([r for r in rows if r['budget_tokens']==b],2)
                self.assertEqual(len(selected),4)
                self.assertEqual({r['budget_tokens'] for r in selected},{b})
        self.assertFalse(docs[0]&docs[1] or docs[0]&docs[2] or docs[1]&docs[2])

    def test_bad_source_shape_rejected(self):
        _,rows=simple.load_inputs(study.DATA,'dev')
        with self.assertRaises(ValueError): data.derive_requests(rows[:-1])
        rows=deepcopy(rows); rows[1]['focus_topic_id']=rows[0]['focus_topic_id']
        with self.assertRaises(ValueError): data.derive_requests(rows)

    def test_exact_requested_prompt_and_no_legacy_or_gold(self):
        frozen=json.loads((study.ROOT/'protocol_v1.json').read_text())['prompt']
        system,user=frozen['system'],frozen['user_template']
        self.assertEqual(system,pure.SYSTEM_PROMPT)
        self.assertEqual(user,pure.USER_TEMPLATE)
        q=requests()[0]; q['user_request']='BAD_LEGACY briefly one short section'; q['answer_format']='BAD_FORMAT'
        messages=pure.build_messages(q,article())
        self.assertNotIn('BAD_',str(messages)); self.assertNotIn('SECRET_GOLD',str(messages))
        for t in article()['topics']: self.assertIn(t['text'],messages[1]['content'])
        for b in data.BUDGETS:
            q['budget_tokens']=b
            self.assertIn(f'{b} Qwen tokens',pure.build_messages(q,article())[1]['content'])

    def generate(self,text=None,fill_cap=False):
        tok=Tokenizer(); tok.eos_token_id=0
        gen=FakeGenerator(text,fill_cap)
        gen.model=SimpleNamespace(generation_config=SimpleNamespace(eos_token_id=[0]))
        q=requests()[0]
        result=pure.generate_request(q,article(),tok,gen,'fingerprint')
        return result,q,tok,gen

    def test_one_call_and_preserve_whitespace_eos(self):
        text='\n'+answer()+'\n  '
        r,q,tok,g=self.generate(text)
        self.assertEqual(len(g.calls),1)
        self.assertEqual(g.calls[0][1],147)
        self.assertEqual(r['generated_text'],text)
        self.assertEqual(r['generation_metadata']['finish_reason'],'eos')
        pure.validate_record(r,q,article(),tok,'fingerprint')
        with self.assertRaises(ValueError): pure.validate_record(r,q,article(),tok,'other')
        bad=deepcopy(r); bad['generated_text']=text.strip()
        with self.assertRaises(ValueError): pure.validate_record(bad,q,article(),tok,'fingerprint')

    def test_cap_missing_and_empty_outputs_are_not_repaired(self):
        r,_,_,g=self.generate(fill_cap=True)
        self.assertEqual(r['generated_text'],'x'*147)
        self.assertEqual(r['topic_sections'],{})
        self.assertEqual(r['generation_metadata']['finish_reason'],'generation_cap')
        r,_,_,g=self.generate('')
        self.assertEqual(r['generated_text'],''); self.assertEqual(r['topic_sections'],{})
        self.assertEqual(len(g.calls),1)
        r,_,_,_=self.generate('### Topic 1\nB.\n### Topic 0\nA.')
        self.assertEqual(r['topic_sections'],{})
        self.assertTrue(r['parser_diagnostics']['out_of_order'])

    def test_overflow_rejected_without_repair_call(self):
        tok=Tokenizer(); tok.eos_token_id=0
        gen=FakeGenerator('x'*151); gen.model=SimpleNamespace(generation_config=SimpleNamespace(eos_token_id=[0]))
        with self.assertRaises(ValueError): pure.generate_request(requests()[0],article(),tok,gen,'f')
        self.assertEqual(len(gen.calls),1)

    def test_simple_code_and_prompt_match_historical_identity(self):
        for split in ('dev','test'):
            meta=json.loads((study.PROJECT/f'outputs/model_scale/qwen3_4b/simple_strict/{split}/predictions.jsonl.meta.json').read_text())
            ident=meta['identity']
            self.assertEqual(ident['implementation_sha256'],study.sha(Path(simple.__file__)))
            self.assertEqual(ident['prompt_sha256'],simple.digest(('\n'.join(simple.prompt_template('strict')[1:])).encode()))

    def test_eleven_metrics_subset_reuses_all_decisions(self):
        saved=json.loads((study.PROJECT/'outputs/evaluation/essential_metrics_extension/qwen3_4b_S_dev.json').read_text())
        for b in (150,250):
            result=study.subset_score(saved,b)
            self.assertTrue(all(k in result['metrics'] for k in study.METRICS))
            self.assertEqual(result['requests'],[r for r in saved['requests'] if r['budget_tokens']==b])
            self.assertEqual(result['metrics']['focus_swap_essential_fact_gain'],saved['metrics']['focus_swap_by_budget'][str(b)]['focus_swap_essential_fact_gain'])
            self.assertEqual(result['metrics']['evaluated_requests'],16)
            self.assertEqual(result['metrics']['essential_eligible_pair_count'],8)

    def test_generation_wrapper_is_one_standard_call(self):
        import ast,inspect
        tree=ast.parse(inspect.getsource(simple.Generator))
        calls=[n for n in ast.walk(tree) if isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute) and n.func.attr=='generate']
        self.assertEqual(len(calls),1)
        self.assertEqual({k.arg for k in calls[0].keywords},{None,'generation_config'})


if __name__=='__main__': unittest.main()
