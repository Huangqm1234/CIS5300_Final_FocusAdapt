from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import build_nli_audit as a

TRANSLATE={'covered':'ENTAILED','contradicted':'CONTRADICTED','uncovered':'NOT_ESTABLISHED'}
CLASSES=list(TRANSLATE.values())

def abstains(e, high_only=False):
 return e['review']['audit_label']=='AMBIGUOUS' or e['review']['confidence'] in (('medium','low') if high_only else ('low',))
def role(e):
 return 'focus' if e['is_focus'] else 'essential_background' if e['is_essential'] else 'nonessential_background'
def category(e):
 n=e['nli']['status']; r=e['review']['audit_label']
 if abstains(e):return 'abstention'
 if n=='covered' and r in ('NOT_ESTABLISHED','CONTRADICTED'):return 'likely_false_positive_coverage'
 if n=='contradicted' and r in ('NOT_ESTABLISHED','ENTAILED'):return 'likely_false_contradiction'
 if n=='uncovered' and r=='ENTAILED':return 'likely_false_negative_entailment'
 if n=='uncovered' and r=='CONTRADICTED':return 'likely_missed_contradiction'
 return 'agreement'
def indicator(e, mode='official', high_only=False):
 old=int(e['nli']['status']=='covered')
 if mode=='official':return old
 if abstains(e,high_only):return {'lower':0,'upper':1,'retain_nli':old}[mode]
 return int(e['review']['audit_label']=='ENTAILED')
def metric(rows,mode='official',high_only=False):
 requests=defaultdict(list)
 for e in rows:requests[e['request_id']].append(e)
 focus=[]; essential=[]; per_request=[]
 for rid,events in sorted(requests.items()):
  f=[e for e in events if e['is_focus']]; b=[e for e in events if not e['is_focus'] and e['is_essential']]
  fc=sum(indicator(e,mode,high_only) for e in f)/len(f) if f else None
  ec=sum(indicator(e,mode,high_only) for e in b)/len(b) if b else None
  if fc is not None:focus.append(fc)
  if ec is not None:essential.append(ec)
  per_request.append(dict(request_id=rid,focus_coverage=fc,essential_coverage=ec,focus_denominator=len(f),essential_denominator=len(b)))
 fm=sum(focus)/len(focus) if focus else None; em=sum(essential)/len(essential) if essential else None
 defined=fm is not None and em is not None
 fas=2*fm*em/(fm+em) if defined and fm+em else 0.
 return dict(focus_coverage=fm,essential_coverage=em,fas=fas,fas_defined=defined,request_count=len(requests),eligible_focus=len(focus),eligible_essential=len(essential),per_request=per_request)
def confusion(rows):
 matrix={n:{r:0 for r in a.LABELS} for n in TRANSLATE}; resolved=[e for e in rows if not abstains(e)]
 for e in rows:matrix[e['nli']['status']][e['review']['audit_label']]+=1
 metrics={}
 for n,label in TRANSLATE.items():
  tp=sum(e['nli']['status']==n and e['review']['audit_label']==label for e in resolved)
  predicted=sum(e['nli']['status']==n for e in resolved); reference=sum(e['review']['audit_label']==label for e in resolved)
  metrics[n]={'tp':tp,'nli_predicted':predicted,'ai_reference':reference,'precision_against_ai':tp/predicted if predicted else None,'recall_against_ai':tp/reference if reference else None}
 agree=sum(TRANSLATE[e['nli']['status']]==e['review']['audit_label'] for e in resolved)
 return dict(events=len(rows),unique_pairs=len({e['audit_key'] for e in rows}),matrix=matrix,resolved_events=len(resolved),abstentions=len(rows)-len(resolved),
  exact_agreement_count=agree,exact_agreement_resolved=agree/len(resolved) if resolved else None,class_metrics=metrics,
  categories=dict(Counter(category(e) for e in rows)),confidence=dict(Counter(e['review']['confidence'] for e in rows)),
  ai_labels=dict(Counter(e['review']['audit_label'] for e in rows)),missing_heading_events=sum(e['topic_missing'] for e in rows),
  no_body_evidence_events=sum(not a.split_units(e['section_text']) for e in rows),
  ai_not_established_events=sum(e['review']['audit_label']=='NOT_ESTABLISHED' for e in rows),
  both_uncovered_events=sum(e['nli']['status']=='uncovered' and e['review']['audit_label']=='NOT_ESTABLISHED' for e in rows),
  compositional_entailment_events=sum(e['review']['compositional_entailment'] for e in rows),
  compositional_nli_uncovered_events=sum(e['review']['compositional_entailment'] and e['nli']['status']=='uncovered' for e in rows),
  coverage_changes=sum(indicator(e,'retain_nli')!=indicator(e) for e in rows))
def compact(metric):return {k:v for k,v in metric.items() if k!='per_request'}

def load_frozen():
 p=a.validate(); assert p['remaining']==0
 frozen=json.loads((a.OUT/'blind_review_freeze.json').read_text())
 assert a.digest(a.OUT/'manifest.json')==frozen['manifest_sha256']
 for path,h in frozen['decision_files'].items():assert a.digest(a.OUT/path)==h
 decisions={d['audit_key']:d for path in frozen['decision_files'] for d in a.read_jsonl(a.OUT/path)}
 assert len(decisions)==p['unique_total']
 events=a.read_jsonl(a.OUT/'events_private.jsonl')
 source_events,_,_=a.extract();assert source_events==events
 for e in events:
  assert e['audit_key']==a.audit_key(e['doc_id'],e['topic_id'],e['section_text'],e['claim'])
  e['review']=decisions[e['audit_key']];e['role']=role(e);e['category']=category(e)
  e['coverage_indicator_delta']=None if abstains(e) else indicator(e,'retain_nli')-indicator(e)
 assert len(events)==1368
 return events,decisions,frozen

def select_queue(events,limit=60):
 groups=defaultdict(list)
 for e in events:groups[e['audit_key']].append(e)
 candidates={k:v for k,v in groups.items() if v[0]['review']['requires_human_review'] or any(category(e)!='agreement' for e in v)}
 selected={k for k,v in candidates.items() if abstains(v[0])}
 assert len(selected)<=limit

 cells=lambda v:{(e['method_id'],e['budget_tokens'],e['role'],e['doc_id'],e['nli']['status'],category(e)) for e in v}
 seen=set().union(*(cells(candidates[k]) for k in selected)) if selected else set()
 while len(selected)<min(limit,len(candidates)):
  k=max(sorted(set(candidates)-selected),key=lambda k:(len(cells(candidates[k])-seen),any(e['review']['compositional_entailment'] for e in candidates[k]),any(e['coverage_indicator_delta'] for e in candidates[k] if e['coverage_indicator_delta'] is not None),candidates[k][0]['review']['requires_human_review']))
  selected.add(k);seen.update(cells(candidates[k]))
 return [candidates[k] for k in sorted(selected)],candidates

def queue_csv(path,groups):
 fields=['priority','audit_key','mapped_event_ids','methods','budgets','roles','original_nli_statuses','audit_label','confidence','claim','section_text','supporting_quote','contradiction_quote','reason','categories','nli_details','human_ground_truth']
 with Path(path).open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=fields,lineterminator='\n');w.writeheader()
  for rows in groups:
   e=rows[0];r=e['review']
   w.writerow(dict(priority='mandatory_abstention' if abstains(e) else 'coverage_change' if any(x['coverage_indicator_delta'] for x in rows) else 'diagnostic',audit_key=e['audit_key'],mapped_event_ids=a.canonical([x['event_id'] for x in rows]),methods=','.join(sorted({x['method_id'] for x in rows})),budgets=','.join(str(v) for v in sorted({x['budget_tokens'] for x in rows})),roles=','.join(sorted({x['role'] for x in rows})),original_nli_statuses=','.join(sorted({x['nli']['status'] for x in rows})),audit_label=r['audit_label'],confidence=r['confidence'],claim=e['claim'],section_text=e['section_text'],supporting_quote=a.canonical(r['supporting_quote']),contradiction_quote=a.canonical(r['contradiction_quote']),reason=r['reason'],categories=','.join(sorted({category(x) for x in rows})),nli_details=a.canonical([{k:x[k] for k in ('event_id','nli')} for x in rows]),human_ground_truth='NOT_YET_REVIEWED'))

def analyze():
 events,decisions,frozen=load_frozen(); m=json.loads((a.OUT/'manifest.json').read_text())
 a.write_rows(a.OUT/'mapped_review.jsonl',events)
 disagreements=[e for e in events if category(e)!='agreement'];a.write_rows(a.OUT/'nli_disagreements.jsonl',disagreements)
 strata={'all':events}
 for method in 'SDC':
  es=[e for e in events if e['method_id']==method];strata[method]=es
  for budget in (150,250):
   bs=[e for e in es if e['budget_tokens']==budget];strata[f'{method}/B{budget}']=bs
   for rr in ('focus','essential_background','nonessential_background'):strata[f'{method}/B{budget}/{rr}']=[e for e in bs if e['role']==rr]
  for rr in ('focus','essential_background','nonessential_background'):strata[f'{method}/{rr}']=[e for e in es if e['role']==rr]
 unique={}
 for e in events:unique[(e['audit_key'],e['nli']['status'])]=e
 statuses=defaultdict(set)
 for e in events:statuses[e['audit_key']].add(e['nli']['status'])
 agreement={'disclaimer':m['disclaimer'],'comparison_unit':'event-weighted; repeated evidence–claim pairs are not independent observations','labels':TRANSLATE,
 'abstention_policy':'Exclude AMBIGUOUS and low confidence from resolved 3-class agreement and precision/recall; retain in four-label matrix.',
 'unique_decision_labels':dict(Counter(d['audit_label'] for d in decisions.values())),'unique_confidence':dict(Counter(d['confidence'] for d in decisions.values())),
 'unique_pair_comparison':confusion(list(unique.values())),'pairs_with_inconsistent_original_statuses':{k:sorted(v) for k,v in statuses.items() if len(v)>1},
 'strata':{k:confusion(v) for k,v in strata.items()}}
 a.write_json(a.OUT/'agreement.json',agreement)
 sensitivity={'disclaimer':'AI-audit sensitivity estimate, not corrected official metrics or human ground truth.',
 'formula':'Per-request focus/all focus facts and essential/nonfocus essential facts; macro-average each component, then harmonic mean. Original denominators and essentiality flags retained.',
 'abstention_policy':'AMBIGUOUS/low: retain_nli keeps official indicator; lower sets abstentions to 0 and upper to 1 as bounds, not judgments. No missing reviews exist. Additional high-confidence-only analysis also abstains on medium.',
 'strata':{}}
 for key,es in strata.items():
  if '/' in key and not key.split('/')[-1].startswith('B'):continue
  if key=='all':continue
  original=metric(es)
  if '/' not in key:
   for field in ('focus_coverage','essential_coverage','fas'):assert abs(original[field]-m['methods'][key]['official_metrics'][field])<1e-12
  modes={mode:metric(es,mode) for mode in ('retain_nli','lower','upper')}
  sensitivity['strata'][key]={'official_recomputed':original,'ai_sensitivity':modes,
    'delta_retain_nli':{k:modes['retain_nli'][k]-original[k] for k in ('focus_coverage','essential_coverage','fas')},
    'high_confidence_only':{mode:compact(metric(es,mode,True)) for mode in ('retain_nli','lower','upper')},
    'abstaining_events':sum(abstains(e) for e in es)}
 a.write_json(a.OUT/'sensitivity.json',sensitivity)

 effects=[]
 for method in 'SDC':
  es=strata[method];rq=defaultdict(list)
  for e in es:rq[e['request_id']].append(e)
  for e in es:
   isf=e['is_focus'];isb=not isf and e['is_essential'];selected=[x for x in rq[e['request_id']] if x['is_focus']] if isf else [x for x in rq[e['request_id']] if not x['is_focus'] and x['is_essential']] if isb else []
   delta=e['coverage_indicator_delta']
   effects.append(dict(event_id=e['event_id'],audit_key=e['audit_key'],role=e['role'],category=category(e),coverage_indicator_delta=delta,
    macro_focus_delta=delta/len(selected)/32 if isf and delta is not None else 0 if delta is not None else None,
    macro_essential_delta=delta/len(selected)/32 if isb and delta is not None else 0 if delta is not None else None))
 a.write_rows(a.OUT/'event_metric_effects.jsonl',effects)
 queue,candidates=select_queue(events);queue_csv(a.OUT/'human_review_queue.csv',queue)
 queue_csv(a.OUT/'human_review_backlog.csv',[candidates[k] for k in sorted(candidates)])
 mandatory={k for k,d in decisions.items() if d['audit_label']=='AMBIGUOUS' or d['confidence']=='low'}
 assert mandatory<={r[0]['audit_key'] for r in queue}
 a.write_json(a.OUT/'queue_manifest.json',{'selection':'Deterministic greedy coverage of method/budget/role/article/NLI/category cells; mandatory abstentions first; informative, not random or prevalence-representative.',
  'priority_queue_unique_pairs':len(queue),'full_candidate_backlog_unique_pairs':len(candidates),'mandatory_abstentions':len(mandatory),
  'reviewer_requested_human_unique_pairs':sum(d['requires_human_review'] for d in decisions.values()),'human_review_completed':0})
 hist=json.loads((a.OUT/'historical_hashes.json').read_text());changed=[p for p,h in hist.items() if not (a.ROOT/p).is_file() or a.digest(a.ROOT/p)!=h]
 assert not changed,changed
 a.write_json(a.OUT/'integrity.json',{'checked_at':a.now(),'source_commit':m['source_commit'],'historical_files_checked':len(hist),'changed':changed,'frozen_decision_files':len(frozen['decision_files']),'unique_reviewed':len(decisions),'events_mapped':len(events),'unreviewed':0,'inference_jobs':0,'gpu_jobs':0})
 print(json.dumps({'reviewed':len(decisions),'mapped':len(events),'disagreements_including_abstentions':len(disagreements),'history_verified':len(hist),
 'results':{k:{'original':v['official_recomputed']['fas'],'ai_retain_nli':v['ai_sensitivity']['retain_nli']['fas'],'lower':v['ai_sensitivity']['lower']['fas'],'upper':v['ai_sensitivity']['upper']['fas']} for k,v in sensitivity['strata'].items()}}))

if __name__=='__main__':analyze()
