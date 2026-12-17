from collections import Counter
from copy import deepcopy
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest
from unittest.mock import patch
from scripts import build_nli_audit as a
from scripts import analyze_nli_audit as z

class AuditTests(unittest.TestCase):
 @classmethod
 def setUpClass(cls):



  tmp=tempfile.TemporaryDirectory();cls.addClassCleanup(tmp.cleanup)
  root=Path(tmp.name);out=root/'audit'
  shutil.copytree(a.OUT,out)
  manifest=json.loads((out/'manifest.json').read_text());sources=manifest['sources']
  historical=json.loads((a.ROOT/'outputs/model_scale/qwen3_4b/setup/historical_manifest.json').read_text())
  for name in sources:
   data=(a.ROOT/name).read_bytes()
   if name=='scoring.md':data=data[:historical[name]['size']]
   if name=='scripts/score.py':
    data=subprocess.check_output(['git','show',manifest['source_commit']+':scripts/score.py'],cwd=a.ROOT)
   dest=root/name;dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes(data)
  for module in {a,z.a}:
   for key,value in (('ROOT',root),('OUT',out)):
    patcher=patch.object(module,key,value);patcher.start();cls.addClassCleanup(patcher.stop)
  cls.events,cls.summaries,_=a.extract()
  cls.manifest=json.loads((a.OUT/'manifest.json').read_text())
  cls.items={r['audit_key']:r for b in cls.manifest['batches'] for r in a.read_jsonl(a.OUT/b['path'])}
  cls.decisions={d['audit_key']:d for p in (a.OUT/'decisions').glob('*.jsonl') for d in a.read_jsonl(p)}

 def test_real_official_and_exp022_full_schema(self):
  for m in 'SDC':
   rows=[e for e in self.events if e['method_id']==m]
   self.assertEqual(len(rows),456)
   self.assertEqual(dict(Counter(e['nli']['status'] for e in rows)),a.EXPECTED[m])
   self.assertEqual(len({e['request_id'] for e in rows}),32)
   self.assertEqual(len({e['fact_id'] for e in rows}),114)
   self.assertTrue(all(set(e['nli'])=={'fact_id','topic_id','claim','is_essential','max_entailment','max_contradiction','entailment_premise','contradiction_premise','status'} for e in rows))

 def test_complete_gold_id_joins_not_positional(self):
  original=a.read_jsonl
  def reversed_rows(path):return list(reversed(original(path)))
  with patch.object(a,'read_jsonl',side_effect=reversed_rows):actual,_,_=a.extract()
  self.assertEqual(actual,self.events)
  self.assertEqual(len({e['event_id'] for e in actual}),1368)

 def test_duplicate_ids_rejected(self):
  with self.assertRaises(AssertionError):a.indexed([{'id':'x'},{'id':'x'}],'id')

 def test_split_and_focus_pairs(self):
  docs={r['doc_id'] for r in a.read_jsonl(a.ROOT/(a.DATA+'articles.jsonl'))}
  self.assertEqual(len(docs),8)
  self.assertEqual({e['doc_id'] for e in self.events},docs)
  for m in 'SDC':
   self.assertEqual(len({e['pair_id'] for e in self.events if e['method_id']==m}),16)

 def test_exact_dedup_and_backmap(self):
  self.assertEqual(len(self.items),936)
  self.assertEqual(set(self.items),{e['audit_key'] for e in self.events})
  for e in self.events:
   self.assertEqual(e['audit_key'],a.audit_key(e['doc_id'],e['topic_id'],e['section_text'],e['claim']))
   self.assertEqual({k:e[k] for k in a.BLIND_KEYS},self.items[e['audit_key']])

 def test_hash_does_not_normalize(self):
  self.assertEqual(a.audit_key('d','t','a','b'),a.audit_key('d','t','a','b'))
  self.assertEqual(len({a.audit_key(*x) for x in [('d','t','a','b'),('d','t','a ','b'),('d','t','a','b '),('d2','t','a','b'),('d','t2','a','b')]}),5)

 def test_blind_only_allowlisted_fields_and_stable_batches(self):
  keys=[]
  for b in self.manifest['batches']:
   path=a.OUT/b['path'];self.assertEqual(a.digest(path),b['sha256'])
   rr=a.read_jsonl(path);self.assertEqual(len(rr),b['count']);self.assertLessEqual(len(rr),30)
   for r in rr:
    self.assertEqual(set(r),{'audit_key','claim','section_text'})
    self.assertEqual(len(r['audit_key']),64);keys.append(r['audit_key'])
  self.assertEqual(keys,sorted(keys));self.assertEqual(len(keys),len(set(keys)))

 def test_missing_and_heading_only_have_no_evidence(self):
  for e in self.events:
   if not a.split_units(e['section_text']):
    d=self.decisions[e['audit_key']]
    self.assertEqual(d['audit_label'],'NOT_ESTABLISHED');self.assertEqual(d['reason_code'],'missing_topic')
    self.assertFalse(d['supporting_quote'])

 def test_all_authored_decisions_schema_and_literal_quotes(self):
  self.assertEqual(set(self.decisions),set(self.items))
  for k,d in self.decisions.items():a.validate_decision(d,self.items[k])

 def test_invalid_quote_and_empty_reason_rejected(self):
  k=next(iter(self.decisions));d=deepcopy(self.decisions[k])
  for mutation in [{'supporting_quote':['FABRICATED QUOTE 123456']},{'reason':''},{'audit_label':'covered'},{'confidence':'certain'}]:
   bad={**d,**mutation}
   with self.assertRaises(AssertionError):a.validate_decision(bad,self.items[k])

 def test_no_empty_entailed_or_contradicted_defaults(self):
  k=next(iter(self.decisions));d=deepcopy(self.decisions[k])
  for lab in ('ENTAILED','CONTRADICTED'):
   d.update(audit_label=lab,supporting_quote=[],contradiction_quote=[],claim_parts_missing=[])
   with self.assertRaises(AssertionError):a.validate_decision(d,self.items[k])

 def test_ambiguous_must_request_human(self):
  k=next(iter(self.decisions));d=deepcopy(self.decisions[k]);d.update(audit_label='AMBIGUOUS',requires_human_review=False)
  with self.assertRaises(AssertionError):a.validate_decision(d,self.items[k])

 def test_resume_counts_missing_batch_and_refuses_overwrite(self):
  with tempfile.TemporaryDirectory() as tmp:
   out=Path(tmp)
   for name in ('manifest.json','events_private.jsonl'):shutil.copy2(a.OUT/name,out/name)
   shutil.copytree(a.OUT/'blind_batches',out/'blind_batches');shutil.copytree(a.OUT/'decisions',out/'decisions')
   (out/'decisions/batch_032.jsonl').unlink()
   with patch.object(a,'OUT',out):
    p=a.validate();self.assertEqual(p['reviewed'],930);self.assertEqual(p['remaining'],6)
    self.assertEqual(p['remaining_batches'],['batch_032.jsonl'])
    with self.assertRaises(AssertionError):a.freeze()
    with self.assertRaisesRegex(AssertionError,'overwrite'):
     a.save_batch(1,[None]*30)

 def test_frozen_hashes_and_full_mapping(self):
  rows,ds,_=z.load_frozen()
  self.assertEqual(len(rows),1368);self.assertEqual(len(ds),936)
  for m in 'SDC':
   value=z.metric([e for e in rows if e['method_id']==m])
   for k in ('focus_coverage','essential_coverage','fas'):
    self.assertAlmostEqual(value[k],self.summaries[m]['official_metrics'][k],places=14)

 def test_confusion_accounting(self):
  rows,_,_=z.load_frozen();c=z.confusion(rows)
  self.assertEqual(sum(sum(v.values()) for v in c['matrix'].values()),1368)
  self.assertEqual(c['resolved_events']+c['abstentions'],1368)
  self.assertEqual(sum(c['categories'].values()),1368)
  self.assertEqual(c['abstentions'],7)

 def test_macro_not_micro_or_per_request_harmonic(self):
  def event(rid,focus,covered):return dict(request_id=rid,is_focus=focus,is_essential=True,nli={'status':'covered' if covered else 'uncovered'})
  rows=[event('a',True,True),event('a',False,False),event('b',True,False),event('b',True,False),event('b',True,False),event('b',False,True)]
  m=z.metric(rows)
  self.assertEqual(m['focus_coverage'],.5);self.assertEqual(m['essential_coverage'],.5);self.assertEqual(m['fas'],.5)

 def test_abstention_bounds_and_noncoverage_swaps(self):
  e=dict(request_id='r',is_focus=True,is_essential=True,nli={'status':'contradicted'},review={'audit_label':'NOT_ESTABLISHED','confidence':'high'})
  self.assertEqual(z.indicator(e),z.indicator(e,'retain_nli'))
  e['review'].update(audit_label='AMBIGUOUS',confidence='low')
  self.assertEqual(z.indicator(e,'lower'),0);self.assertEqual(z.indicator(e,'upper'),1)
  self.assertEqual(z.indicator(e,'retain_nli'),0)

 def test_human_queue_contains_all_abstentions(self):
  rows,ds,_=z.load_frozen();queue,backlog=z.select_queue(rows)
  self.assertEqual(len(queue),60)
  mandatory={k for k,d in ds.items() if d['audit_label']=='AMBIGUOUS' or d['confidence']=='low'}
  self.assertTrue(mandatory<={r[0]['audit_key'] for r in queue})
  self.assertTrue({k for k,d in ds.items() if d['requires_human_review']}<=set(backlog))

 def test_fas_bounds_and_event_delta_conservation(self):
  rows,_,_=z.load_frozen()
  effects=a.read_jsonl(a.OUT/'event_metric_effects.jsonl')
  for m in 'SDC':
   es=[e for e in rows if e['method_id']==m];old=z.metric(es);new=z.metric(es,'retain_nli')
   self.assertLessEqual(z.metric(es,'lower')['fas'],new['fas']);self.assertLessEqual(new['fas'],z.metric(es,'upper')['fas'])
   ee=[e for e in effects if e['event_id'].startswith(m+':')]
   for field in ('focus','essential'):
    delta=sum(e[f'macro_{field}_delta'] or 0 for e in ee)
    self.assertAlmostEqual(delta,new[field+'_coverage']-old[field+'_coverage'])

if __name__=='__main__':unittest.main()
