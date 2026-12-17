import csv
import json
from pathlib import Path
import re
import sys
ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT/'scripts'))
import build_nli_audit as a
import analyze_nli_audit as z
P=Path(__file__).resolve().parent
rows,decisions,frozen=z.load_frozen()
assert len(rows)==1368 and len(decisions)==936
assert len(a.read_jsonl(P/'mapped_review.jsonl'))==1368
assert a.read_jsonl(P/'mapped_review.jsonl')==rows
assert a.read_jsonl(P/'nli_disagreements.jsonl')==[e for e in rows if z.category(e)!='agreement']
assert len(a.read_jsonl(P/'nli_disagreements.jsonl'))==257
examples=a.read_jsonl(P/'checked_examples.jsonl')
assert len(examples)==18 and sum(e['category']!='agreement' for e in examples)==17
by_id={e['event_id']:e for e in rows}
for ex in examples:
 assert all(ex[k]==v for k,v in by_id[ex['event_id']].items())
for name,expected in [('human_review_queue.csv',60),('human_review_backlog.csv',258)]:
 with (P/name).open() as f:qr=list(csv.DictReader(f))
 assert len(qr)==expected and len({r['audit_key'] for r in qr})==expected
 assert {k for k,d in decisions.items() if d['audit_label']=='AMBIGUOUS' or d['confidence']=='low'}<={r['audit_key'] for r in qr}
 for r in qr:
  assert r['human_ground_truth']=='NOT_YET_REVIEWED'
  for eid in json.loads(r['mapped_event_ids']):
   e=by_id[eid];assert r['audit_key']==e['audit_key'] and r['section_text']==e['section_text'] and r['claim']==e['claim']
for name,count in [('audit_tests.log',19),('full_tests.log',149)]:
 log=(P/'validation'/name).read_text()
 assert f'Ran {count} tests' in log and '\nOK\n' in log and 'FAILED (' not in log
assert 'Exact corpus reproduction passed' in (P/'validation/corpus_reproduction.log').read_text()
protected=json.loads((P/'historical_hashes.json').read_text())
assert all((ROOT/p).is_file() and a.digest(ROOT/p)==h for p,h in protected.items())

articles=a.indexed(a.read_jsonl(ROOT/(a.DATA+'articles.jsonl')),'doc_id')
facts=a.read_jsonl(ROOT/(a.DATA+'facts.jsonl'))
for f in facts:
 t=next(t for t in articles[f['doc_id']]['topics'] if t['topic_id']==f['topic_id'])
 assert t['text'][f['evidence_start_char']:f['evidence_end_char']]==f['evidence_quote']

for target in re.findall(r'\]\(([^)]+)\)',(ROOT/'nli-audit.md').read_text()):assert (ROOT/target).exists(),target
progress=json.loads((P/'progress.json').read_text())
progress.update(state='COMPLETE',analysis_complete=True,tests_passed=True,remaining=0,updated_at=a.now())
a.write_json(P/'progress.json',progress)
completion={'completed_at':a.now(),'state':'COMPLETE','source_commit':progress['source_commit'],'rubric_version':a.RUBRIC,'reviewer':progress['reviewer'],'model':'unknown',
 'unique_reviewed':936,'mapped_events':1368,'unreviewed':0,'batches':32,'disagreements':250,'abstaining_events':7,'checked_examples':18,'priority_human_queue':60,'candidate_backlog':258,
 'new_tests_passed':19,'all_tests_passed':149,'historical_files_unchanged':len(protected),'gold_source_quote_offsets_verified':len(facts),'gpu_jobs':0,
 'disclaimer':'Codex AI-assisted review, not human ground truth','remaining_work_for_this_audit':[],
 'future_optional_work':'Actual human adjudication is not yet done. No 4B/Test audit or model scaling authorized by this completion.'}
a.write_json(P/'completion.json',completion)

paths=[f for f in P.rglob('*') if f.is_file() and '__pycache__' not in f.parts and f.name!='artifact_manifest.json']
paths += [ROOT/p for p in ('scripts/build_nli_audit.py','scripts/analyze_nli_audit.py','tests/test_nli_audit.py','nli-audit.md')]
a.write_json(P/'artifact_manifest.json',{'files':{str(f.relative_to(ROOT)):a.digest(f) for f in sorted(paths)}})
print(json.dumps(completion,indent=2))
