import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from score import read_jsonl, validate_inputs, split_units, fact_status
OUT = ROOT / 'outputs/evaluation_audit/1_7b_dev_codex'
DATA = 'dataset/V1/M1_Data_Submission/dev/'
METHODS = {
 'S': ('outputs/simple_baseline/qwen3_1_7b_strict/dev_predictions.jsonl', 'outputs/simple_baseline/qwen3_1_7b_strict/dev_score.json'),
 'D': ('outputs/strong_baseline/qwen3_1_7b_direct_strict/dev_predictions.jsonl', 'outputs/strong_baseline/qwen3_1_7b_direct_strict/dev_score.json'),
 'C': ('outputs/strong_baseline/iterative_research/exp_022/predictions.jsonl', 'outputs/strong_baseline/iterative_research/exp_022/score.json'),
}
EXPECTED = {'S':dict(covered=51,contradicted=44,uncovered=361),'D':dict(covered=27,contradicted=69,uncovered=360),'C':dict(covered=45,contradicted=75,uncovered=336)}
RUBRIC = 'section-semantic-v1'
LABELS = ('ENTAILED','CONTRADICTED','NOT_ESTABLISHED','AMBIGUOUS')
BLIND_KEYS = {'audit_key','claim','section_text'}
def now(): return datetime.now(timezone.utc).isoformat()
def digest(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def canonical(x): return json.dumps(x,ensure_ascii=False,sort_keys=True,separators=(',',':'))
def audit_key(doc, topic, section, claim):
 return hashlib.sha256(canonical([doc,topic,section,claim]).encode()).hexdigest()
def write_json(path, obj):
 Path(path).write_text(json.dumps(obj,ensure_ascii=False,indent=2)+'\n')
def write_rows(path, rows):
 Path(path).write_text(''.join(canonical(r)+'\n' for r in rows))
def indexed(rows, key):
 result={r[key]:r for r in rows}
 assert len(result)==len(rows), f'duplicate {key}'
 return result

def extract():
 facts=read_jsonl(ROOT/(DATA+'facts.jsonl')); requests=indexed(read_jsonl(ROOT/(DATA+'requests.jsonl')),'request_id')
 articles=indexed(read_jsonl(ROOT/(DATA+'articles.jsonl')),'doc_id')
 assert len(facts)==114 and len(requests)==32 and len(articles)==8
 assert all(f['verification_status']=='verified_by_team' and f['essentiality_status']=='reviewed_by_team' for f in facts)
 gold=indexed(facts,'fact_id'); pairs=defaultdict(list)
 for r in requests.values():
  assert r['doc_id'] in articles
  assert set(r['required_topic_ids'])=={t['topic_id'] for t in articles[r['doc_id']]['topics']}
  pairs[r['pair_id']].append(r)
 assert len(pairs)==16
 for members in pairs.values():
  assert len(members)==2
  a,b=members
  assert all(a[k]==b[k] for k in ('doc_id','required_topic_ids','budget_tokens')) and a['focus_topic_id']!=b['focus_topic_id']
 events=[]; summaries={}; paths=[DATA+n+'.jsonl' for n in ('articles','requests','facts')]
 for method,(pp,sp) in METHODS.items():
  paths.extend([pp,sp]); predictions=read_jsonl(ROOT/pp); validate_inputs(predictions,facts)
  preds=indexed(predictions,'request_id'); score=json.loads((ROOT/sp).read_text()); scored=indexed(score['requests'],'request_id')
  assert set(preds)==set(scored)==set(requests)
  counts=Counter()
  for rid in sorted(requests):
   p=preds[rid]; r=requests[rid]; sr=scored[rid]
   for k in ('doc_id','focus_topic_id','required_topic_ids','pair_id','budget_tokens'):
    assert p[k]==r[k]==sr[k], (method,rid,k)
   selected={f['fact_id'] for f in facts if f['doc_id']==r['doc_id'] and f['topic_id'] in r['required_topic_ids']}
   ds=indexed(sr['fact_decisions'],'fact_id')
   assert set(ds)==selected
   for fid in sorted(selected):
    f=gold[fid]; n=ds[fid]
    for k in ('claim','topic_id','is_essential'): assert n[k]==f[k]
    section=p['topic_sections'].get(f['topic_id'],''); units=split_units(section)
    assert n['status']==(fact_status(n['max_entailment'],n['max_contradiction'],.5) if units else 'uncovered')
    for k in ('entailment_premise','contradiction_premise'): assert n[k] is None or n[k] in units
    counts[n['status']]+=1
    events.append(dict(event_id=f'{method}:{rid}:{fid}',method_id=method,request_id=rid,pair_id=r['pair_id'],doc_id=f['doc_id'],topic_id=f['topic_id'],fact_id=fid,
     claim=f['claim'],section_text=section,audit_key=audit_key(f['doc_id'],f['topic_id'],section,f['claim']),budget_tokens=r['budget_tokens'],
     is_focus=f['topic_id']==r['focus_topic_id'],is_essential=f['is_essential'],
     topic_missing=f['topic_id'] not in p['topic_sections'],topic_empty=not section.strip(),nli=n))
  assert dict(counts)==EXPECTED[method] and sum(counts.values())==456
  assert score['metrics']['fact_status_counts']==dict(counts)
  summaries[method]={'events':456,'counts':dict(counts),'official_metrics':score['metrics'],'schema':'full fact_decisions fields (including exp_022)'}
 assert len(events)==1368 and len({e['event_id'] for e in events})==1368
 return sorted(events,key=lambda e:e['event_id']),summaries,paths

def build():
 assert not (OUT/'manifest.json').exists(), 'Use validate/resume; never overwrite corpus'
 events,summaries,paths=extract(); unique={}
 for e in events:
  row={k:e[k] for k in BLIND_KEYS}
  if e['audit_key'] in unique: assert unique[e['audit_key']]==row
  unique[e['audit_key']]=row

 rows=[unique[k] for k in sorted(unique)]
 (OUT/'blind_batches').mkdir(parents=True,exist_ok=True); (OUT/'decisions').mkdir(exist_ok=True)
 batches=[]
 for start in range(0,len(rows),30):
  name=f'blind_batches/batch_{start//30+1:03d}.jsonl'; write_rows(OUT/name,rows[start:start+30]); batches.append({'path':name,'sha256':digest(OUT/name),'count':len(rows[start:start+30])})
 write_rows(OUT/'events_private.jsonl',events)
 paths+=['audit-request.md','scoring.md','scripts/score.py','dataset/V1/M1_Data_Submission/data.md','outputs/strong_baseline/iterative_research/exp_022/summary.json','outputs/strong_baseline/iterative_research/exp_022/content_audit.json']

 tracked=subprocess.check_output(['git','ls-files','-z'],cwd=ROOT).decode().split('\0')
 protected={p:digest(ROOT/p) for p in tracked if p and (ROOT/p).is_file()}
 write_json(OUT/'historical_hashes.json',protected)
 manifest={'created_at':now(),'source_commit':subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
 'branch':subprocess.check_output(['git','branch','--show-current'],cwd=ROOT,text=True).strip(),
 'reviewer':'Codex AI-assisted semantic review','model':'unknown','rubric_version':RUBRIC,'disclaimer':'Codex AI-assisted review, not human ground truth',
 'sources':{p:digest(ROOT/p) for p in paths},'events_sha256':digest(OUT/'events_private.jsonl'),'events':1368,'unique_pairs':len(rows),'methods':summaries,'batches':batches,
 'deduplication':'SHA256 of UTF-8 canonical JSON [doc_id,topic_id,literal section_text,literal claim]; no normalization',
 'blinding':'Review only blind_batches: opaque audit_key, claim, section_text. Full manifests/NLI records not displayed until decisions frozen. Aggregate expectations and investigation leads already supplied by task; prior project context can limit independence.'}
 write_json(OUT/'manifest.json',manifest); validate()
 print(json.dumps({'events':1368,'unique_pairs':len(rows),'batches':len(batches),'counts':{k:v['counts'] for k,v in summaries.items()}}))

def validate_decision(d,item):
 assert d['audit_key']==item['audit_key'] and d['audit_label'] in LABELS
 assert d['confidence'] in ('high','medium','low')
 assert isinstance(d['reason'],str) and len(d['reason'].strip())>=12
 assert isinstance(d['claim_parts_missing'],list)
 assert isinstance(d['supporting_quote'],list) and isinstance(d['contradiction_quote'],list)
 for q in d['supporting_quote']+d['contradiction_quote']:
  assert isinstance(q,str) and q and q in item['section_text'], ('invalid quote',d['audit_key'],q)
 if d['audit_label']=='ENTAILED': assert d['supporting_quote'] and not d['claim_parts_missing']
 if d['audit_label']=='CONTRADICTED': assert d['contradiction_quote']
 if not item['section_text'].strip():
  assert d['audit_label']=='NOT_ESTABLISHED' and d['reason_code']=='missing_topic'
 if d['audit_label']=='AMBIGUOUS' or d['confidence']=='low': assert d['requires_human_review'] is True
 assert type(d['requires_human_review']) is bool and type(d['compositional_entailment']) is bool
 assert d['reviewer']=='Codex AI-assisted semantic review' and d['rubric_version']==RUBRIC

def validate():
 m=json.loads((OUT/'manifest.json').read_text())
 assert digest(OUT/'events_private.jsonl')==m['events_sha256']
 for p,h in m['sources'].items(): assert digest(ROOT/p)==h, p
 items={}; batch_by_key={}
 for b in m['batches']:
  assert digest(OUT/b['path'])==b['sha256']
  rr=read_jsonl(OUT/b['path']); assert len(rr)==b['count']
  for r in rr:
   assert set(r)==BLIND_KEYS and r['audit_key'] not in items
   items[r['audit_key']]=r; batch_by_key[r['audit_key']]=Path(b['path']).name
 assert len(items)==m['unique_pairs']
 ds={}; complete=[]
 for p in sorted((OUT/'decisions').glob('batch_*.jsonl')):
  rows=read_jsonl(p)
  expected={k for k,v in batch_by_key.items() if v==p.name}
  assert {d['audit_key'] for d in rows}==expected
  for d in rows:
   assert d['audit_key'] not in ds
   validate_decision(d,items[d['audit_key']]); ds[d['audit_key']]=d
  complete.append(p.name)
 progress={'updated_at':now(),'source_commit':m['source_commit'],'rubric_version':RUBRIC,'reviewer':m['reviewer'],'model':'unknown','unique_total':len(items),'reviewed':len(ds),'remaining':len(items)-len(ds),
 'completed_batches':complete,'remaining_batches':[Path(b['path']).name for b in m['batches'] if Path(b['path']).name not in complete],
 'state':('COMPLETE' if (OUT/'completion.json').exists() else 'BLIND_LABELS_COMPLETE') if len(ds)==len(items) else 'IN_PROGRESS',
 'mapped_events_reviewed':sum(e['audit_key'] in ds for e in read_jsonl(OUT/'events_private.jsonl'))}
 write_json(OUT/'progress.json',progress)
 return progress

def save_batch(number, authored):
 
 name=f'batch_{number:03d}.jsonl'; items=read_jsonl(OUT/'blind_batches'/name)
 assert len(authored)==len(items)
 dest=OUT/'decisions'/name; assert not dest.exists(), 'Frozen batch; do not overwrite'
 rows=[]
 for item,a in zip(items,authored,strict=True):
  label,conf,reason,quotes,missing,cquotes,code,human,composition=a
  d=dict(audit_key=item['audit_key'],audit_label=label,confidence=conf,reason=reason,supporting_quote=quotes,claim_parts_missing=missing,contradiction_quote=cquotes,
   reason_code=code,requires_human_review=human,compositional_entailment=composition,reviewer='Codex AI-assisted semantic review',model='unknown',rubric_version=RUBRIC,reviewed_at=now())
  validate_decision(d,item); rows.append(d)
 write_rows(dest,rows); progress=validate()
 with (OUT/'progress_history.jsonl').open('a') as f:f.write(canonical({**progress,'saved_batch':name,'decision_sha256':digest(dest)})+'\n')
 print(json.dumps({k:progress[k] for k in ('reviewed','remaining','mapped_events_reviewed')}))

def freeze():
 p=validate(); assert p['remaining']==0
 target=OUT/'blind_review_freeze.json'; assert not target.exists()
 write_json(target,{'frozen_at':now(),'manifest_sha256':digest(OUT/'manifest.json'),'decision_files':{str(f.relative_to(OUT)):digest(f) for f in sorted((OUT/'decisions').glob('*.jsonl'))},'progress':p})

if __name__=='__main__':
 parser=argparse.ArgumentParser();parser.add_argument('action',choices=['build','validate','freeze']);args=parser.parse_args()
 if args.action=='build':build()
 elif args.action=='freeze':freeze()
 else:print(json.dumps(validate(),indent=2))
