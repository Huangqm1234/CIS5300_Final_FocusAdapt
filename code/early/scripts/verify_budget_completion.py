import json
from datetime import datetime
from pathlib import Path
from scripts import budget_scaling as study, simple_baseline as simple, pure_strong as pure, score


def timestamp(value):
    return datetime.fromisoformat(value)


def main():
    root=study.ROOT
    protocol=study.verify_protocol()
    config,_,_,tok=study.model()
    smoke=json.loads((root/'smoke_passed.json').read_text())
    freeze=json.loads((root/'test_freeze.json').read_text())
    protocol_hash=study.sha(root/'protocol_v1.json')
    assert smoke['status']=='passed' and smoke['protocol_sha256']==protocol_hash
    assert freeze['protocol_sha256']==protocol_hash
    for name,h in freeze['dev_sha256'].items():
        assert study.sha(root/name)==h
    expected_decoding={'do_sample':False,'num_beams':1,'repetition_penalty':1.0}
    runs=[]
    for split in ('train','dev','test'):
        articles,requests=simple.load_inputs(study.DERIVED,split)
        for method in study.METHODS:
            budgets=(150,500) if split=='train' else ((300,500) if method=='simple_strict' else study.BUDGETS)
            for b in budgets:
                folder=root/method/f'b{b}'/split
                selected=[q for q in requests if q['budget_tokens']==b]
                if split=='train':selected=simple.select_pairs(selected,2)
                rows=score.read_jsonl(folder/'predictions.jsonl')
                meta=json.loads((folder/'predictions.jsonl.meta.json').read_text())
                assert meta['status']=='complete' and len(rows)==len(selected)
                assert [r['request_id'] for r in rows]==[q['request_id'] for q in selected]
                assert len(meta['attempts'])==1
                a=meta['attempts'][0]
                assert a['resumed_requests']==0
                assert a['dtype']=='torch.bfloat16' and a['decoding']==expected_decoding
                assert a['environment']['slurm_job_id']=='1547819'
                assert a['environment']['gpus'][0]['bf16_supported'] is True
                assert len(a['environment']['gpus'])==1
                start,finish=map(timestamp,(a['started_at_utc'],a['finished_at_utc']))
                assert timestamp(protocol['created_at_utc']) < start < finish
                if split=='train':assert finish<=timestamp(smoke['finished_at_utc'])
                if split=='dev':assert timestamp(smoke['finished_at_utc'])<start<finish<timestamp(freeze['created_at_utc'])
                if split=='test':assert timestamp(freeze['created_at_utc'])<start
                calls=0
                for r,q in zip(rows,selected):
                    if method=='pure_strong':
                        pure.validate_record(r,q,articles[q['doc_id']],tok,meta['run_fingerprint'])
                        assert r['generation_metadata']['generation_calls']==1
                        calls+=1
                    else:
                        assert len(r['generation_metadata']['topics'])==len(q['required_topic_ids'])
                        calls+=len(q['required_topic_ids'])
                generation=json.loads((folder/'generation_command.json').read_text())
                assert generation['exit_code']==0 and generation['slurm_job_id']=='1547819'
                if split!='train':
                    scored=json.loads((folder/'score.json').read_text())
                    command=json.loads((folder/'score_command.json').read_text())
                    assert command['exit_code']==0 and command['slurm_job_id']=='1547819'
                    assert scored['run']['nli']['device'].startswith('cuda')
                    assert scored['run']['tokenizer']['model_id']==config['model_id']
                    assert scored['run']['tokenizer']['revision']==config['revision']
                    assert scored['metrics']['evaluated_requests']==len(selected)
                runs.append(dict(split=split,method=method,budget=b,requests=len(rows),calls=calls,
                    started_at_utc=a['started_at_utc'],finished_at_utc=a['finished_at_utc'],
                    gpu_uuid=a['runtime']['gpu_uuid'],peak_allocated_bytes=a['runtime']['peak_allocated_bytes'],
                    elapsed_generation_seconds=generation['elapsed_seconds'],
                    elapsed_scoring_seconds=command['elapsed_seconds'] if split!='train' else 0))
    assert sum(r['requests'] for r in runs if r['split']=='train')==16
    assert sum(r['requests'] for r in runs if r['split']=='dev')==96
    assert sum(r['requests'] for r in runs if r['split']=='test')==192
    assert len({r['gpu_uuid'] for r in runs})==1
    result=dict(status='passed',protocol_sha256=protocol_hash,runs=runs,
        new_gpu_requests=304,new_dev_test_requests=288,train_smoke_requests=16,
        generation_calls=sum(r['calls'] for r in runs),
        timeline='Frozen protocol before Train smoke; complete smoke before Dev; complete Dev freeze before Test',
        retries_or_resumes=0,hardware='All new generation on the same NVIDIA L40S GPU; historical Simple retained on its original GPU',
        verification_scope='New-run gates and actual command exits; full 384-request score/raw-stream validation is in analysis/validation.json')
    study.save(root/'analysis/execution_gates.json',result)
    print(json.dumps({k:v for k,v in result.items() if k!='runs'},indent=2))


if __name__=='__main__':main()
