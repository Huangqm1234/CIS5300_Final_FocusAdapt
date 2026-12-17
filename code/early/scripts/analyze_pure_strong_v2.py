from collections import Counter
from datetime import datetime
import csv
import json
from pathlib import Path
import statistics
from scripts import run_pure_strong_v2 as study, budget_scaling as old
from scripts import simple_baseline as simple, pure_strong as v1, pure_strong_v2 as v2, score
from scripts.analyze_budget_scaling import records_for, verify_decisions

OUT=study.ROOT/'analysis'


def table(rows, columns):
    result=['| '+' | '.join(label for label,key in columns)+' |',
            '| '+' | '.join('---' for _ in columns)+' |']
    for r in rows:
        values=[r[key] for label,key in columns]
        result.append('| '+' | '.join(f'{v:.6f}' if isinstance(v,float) else str(v) for v in values)+' |')
    return '\n'.join(result)


def collect():
    protocol=study.verify_protocol()
    config,_,_,tok=old.model()
    smoke=json.loads((study.ROOT/'smoke_passed.json').read_text())
    freeze=json.loads((study.ROOT/'test_freeze.json').read_text())
    protocol_hash=study.sha(study.ROOT/'protocol_v2.json')
    assert smoke['protocol_sha256']==freeze['protocol_sha256']==protocol_hash
    for name,h in freeze['dev_sha256'].items(): assert study.sha(study.ROOT/name)==h
    runs=[]; shares=[]; examples=[]; execution=[]; positions=[]
    for split,n in [('train',4),('dev',16),('test',32)]:
        articles,requests=simple.load_inputs(study.DERIVED,split)
        facts=score.read_jsonl(study.DATA/split/'facts.jsonl') if split!='train' else None
        for b in ((150,500) if split=='train' else study.BUDGETS):
            selected=[q for q in requests if q['budget_tokens']==b]
            if split=='train': selected=simple.select_pairs(selected,2)
            for arm,method in ([('P2','pure_strong_v2')] if split=='train' else
                               [('S','simple_strict'),('P1','pure_strong'),('P2','pure_strong_v2')]):
                folder=(study.ROOT if arm=='P2' else old.ROOT)/method/f'b{b}'/split
                if arm=='P2':
                    path=folder/'predictions.jsonl'
                    records=score.read_jsonl(path)
                else: path,records=records_for(method,b,split)
                assert len(records)==n
                assert [r['request_id'] for r in records]==[q['request_id'] for q in selected]
                assert all(c==2 for c in Counter(r['pair_id'] for r in records).values())
                meta=json.loads(path.with_suffix('.jsonl.meta.json').read_text())
                assert meta['status']=='complete'
                identity=meta['identity']
                assert identity['model_revision']==config['revision'] and identity['model_id']==config['model_id']
                assert simple.digest(json.dumps(identity,sort_keys=True).encode())==meta['run_fingerprint']
                assert all(a['dtype']=='torch.bfloat16' for a in meta['attempts'])
                if arm=='S':
                    data=study.DATA if b in (150,250) else study.DERIVED
                    _,all_requests=simple.load_inputs(data,split)
                    expected,fp=simple.run_identity(config,split,data,all_requests if b in (150,250) else selected,path,'strict')
                    simple.prepare_output(path,expected,fp,all_requests if b in (150,250) else selected,articles,tok,True)
                else:
                    pure=v2 if arm=='P2' else v1
                    for r,q in zip(records,selected): pure.validate_record(r,q,articles[q['doc_id']],tok,meta['run_fingerprint'])
                audit=old.diagnostics(records,articles,tok)
                assert audit==json.loads((folder/'audit.json').read_text())
                if arm=='P2':
                    expected,fp=study.identity_for(config,split,selected,path)
                    assert identity==expected and meta['run_fingerprint']==fp
                    assert len(meta['attempts'])==1
                    attempt=meta['attempts'][0]
                    assert attempt['resumed_requests']==0
                    assert attempt['decoding']==dict(do_sample=False,num_beams=1,repetition_penalty=1.0)
                    assert attempt['environment']['gpus'][0]['bf16_supported']
                    start=datetime.fromisoformat(attempt['started_at_utc'])
                    finish=datetime.fromisoformat(attempt['finished_at_utc'])
                    assert datetime.fromisoformat(protocol['created_at_utc']) < start < finish
                    if split=='train': assert finish<=datetime.fromisoformat(smoke['finished_at_utc'])
                    if split=='dev': assert datetime.fromisoformat(smoke['finished_at_utc'])<start<finish<datetime.fromisoformat(freeze['created_at_utc'])
                    if split=='test': assert datetime.fromisoformat(freeze['created_at_utc'])<start
                    command=json.loads((folder/'generation_1_command.json').read_text())
                    assert command['exit_code']==0
                    execution.append(dict(split=split,budget=b,requests=n,job_id=attempt['slurm_job_id'],
                        gpu_uuid=attempt['runtime']['gpu_uuid'],generation_seconds=command['elapsed_seconds'],
                        started_at_utc=attempt['started_at_utc'],finished_at_utc=attempt['finished_at_utc']))
                if split=='train': continue
                result=json.loads((folder/'score.json').read_text())
                verify_decisions(records,result,facts,tok)
                m=result['metrics']; settings=protocol['scoring']
                assert m['evaluated_requests']==n and result['run']['threshold']==settings['threshold']
                assert all(result['run']['nli'][k]==settings[k] for k in ('model_id','revision','batch_size','max_length'))
                assert result['run']['nli']['dtype']=='torch.float32'
                assert result['run']['tokenizer']['revision']==config['revision']
                if arm=='P2':
                    assert result['run']['nli']['device'].startswith('cuda')
                    assert json.loads((folder/'score_1_command.json').read_text())['exit_code']==0
                ds=audit['requests']
                row=dict(split=split,budget=b,arm=arm,requests=n,**{k:m[k] for k in old.METRICS},
                    complete=sum(d['complete_nonempty'] for d in ds),
                    mean_tokens=statistics.mean(d['tokens'] for d in ds),
                    min_tokens=min(d['tokens'] for d in ds),max_tokens=max(d['tokens'] for d in ds),
                    calls=sum(d['calls'] for d in ds),eos=sum(d['eos'] for d in ds),
                    cap_stops=sum(d['calls']-d['eos'] for d in ds),cap_hits=sum(d['cap_hits'] for d in ds),
                    missing_topics=sum(len(d['parser']['missing_topic_ids']) for d in ds),
                    empty_topics=sum(len(d['parser']['empty_body_topic_ids']) for d in ds),
                    malformed_headings=sum(len(d['parser']['extra_headings']) for d in ds),
                    reordered=sum(d['parser']['out_of_order'] for d in ds),
                    token_pairs=m['eligible_pair_counts'][score.TOKEN_GAIN],fact_pairs=m['eligible_pair_counts'][score.FACT_GAIN],
                    essential_pairs=m['essential_eligible_pair_count'],skips=m['pairs_skipped'],essential_skips=m['essential_pairs_skipped'],
                    fact_status_counts=m['fact_status_counts'],score_sha256=study.sha(folder/'score.json'),
                    predictions_path=str(path.relative_to(study.PROJECT)),predictions_sha256=study.sha(path))
                runs.append(row)
                for pos in sorted({d['focus_position'] for d in ds}):
                    group=[(d,r) for d,r in zip(ds,result['requests']) if d['focus_position']==pos]
                    positions.append(dict(split=split,budget=b,arm=arm,focus_position=pos,requests=len(group),
                        focus_missing_or_empty=sum(d['focus_missing_or_empty'] for d,r in group),
                        focus_essential_coverage=score.mean(r['focus_essential_coverage'] for d,r in group),
                        essential_coverage=score.mean(r['essential_coverage'] for d,r in group)))
                for t,v in m['per_topic_token_shares'].items(): shares.append(dict(split=split,budget=b,arm=arm,topic_id=t,share=v))
                if arm=='P2':
                    for p,r,d in zip(records,result['requests'],ds):
                        examples.append(dict(split=split,budget=b,request_id=p['request_id'],doc_id=p['doc_id'],
                            title=articles[p['doc_id']]['title'],focus_topic_id=p['focus_topic_id'],
                            generated_text=p['generated_text'],diagnostics=d,
                            focus_essential_coverage=r['focus_essential_coverage'],essential_coverage=r['essential_coverage'],
                            contradicted=[f for f in r['fact_decisions'] if f['status']=='contradicted']))
    assert sum(r['requests'] for r in execution if r['split']=='dev')==64
    assert sum(r['requests'] for r in execution if r['split']=='test')==128
    assert sum(r['requests'] for r in execution if r['split']=='train')==8
    study.save(OUT/'comparison.json',runs)
    study.save(OUT/'examples.json',examples)
    study.save(OUT/'execution_validation.json',dict(status='passed',protocol_sha256=protocol_hash,
        new_scored_answers=192,train_smoke_answers=8,control_answers_reused=384,unaccounted_requests=0,
        dev_pairs=32,test_pairs=64,execution=execution,
        verified='Exact requests, raw IDs/text, retokenization, parsing, score decisions and 11 aggregates, model/tokenizer, FP32 NLI, timeline, no retries'))
    with (OUT/'topic_token_shares.csv').open('x') as f:
        writer=csv.DictWriter(f,fieldnames=list(shares[0]));writer.writeheader();writer.writerows(shares)
    with (OUT/'focus_position.csv').open('x') as f:
        writer=csv.DictWriter(f,fieldnames=list(positions[0]));writer.writeheader();writer.writerows(positions)
    metric_cols=list(zip(('FC','EBC','TG','FG','BVR','FAS','TS','BU','FEC','EG','E-FAS'),old.METRICS))
    text=[]
    for split in ('dev','test'):
        group=[r for r in runs if r['split']==split]
        text+=['## '+split.title()+' — all eleven metrics',table(group,[('B','budget'),('Arm','arm'),*metric_cols,('Complete','complete')]),
               '## '+split.title()+' — diagnostics',table(group,[(k,k) for k in ('budget','arm','requests','mean_tokens','calls','eos','cap_stops','cap_hits','missing_topics','empty_topics','malformed_headings','reordered','token_pairs','fact_pairs','essential_pairs')])]
    (OUT/'tables.md').write_text('\n\n'.join(text)+'\n')
    print(json.dumps(runs,indent=2))


if __name__=='__main__': collect()
