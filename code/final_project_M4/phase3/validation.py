from time import perf_counter_ns,time_ns,perf_counter
import torch
from phase25.metrics import evaluate,macro
from .common import *
from .metrics import enhance


def schedule(locked):

    plans={}
    for b in B:
        plans[str(b)]={k:k for k in METHODS}
        plans[str(b)]['C4']=routed(locked['route'],b)
        if locked['C5']==H5:
            plans[str(b)]['C5']='C1'
    return plans


def validate(run,articles,requests):
    locked=read(D/'locked.json')
    assert locked['route']==read(D/'route.json')['chosen']
    assert all(digest(p.read_bytes())==locked['checkpoints'][k] for k,p in WEIGHTS.items())
    plans=schedule(locked)
    lock(D/'schedule.json',plans)
    run.articles=run.fb.articles=articles
    run.fb.classifier.cache.clear()
    run.d.cache_prefixes([])
    run.preload(list(WEIGHTS))

    run.d.gen([[run.tok.bos_token_id or 1,1]]*16,3,share=False)
    results={name:{} for name in METHODS}
    for b in B:
        batch=subset(requests,b)
        for name in METHODS:
            method=plans[str(b)][name]
            path=validation_path(method,b)
            path.mkdir(parents=True,exist_ok=True)
            dest=path/'predictions.jsonl'
            if name!=method:
                assert dest.exists() and name in ('C4','C5')
            start=perf_counter()
            if not dest.exists():
                rows,cost=run.timed(batch,method,path,locked['C5'] if method=='C5' else None)
                save(path/'cost.json',cost)
                save_rows(dest,rows)
            assert dest.stat().st_mtime_ns>=locked['locked_ns']
            if name!=method:
                item=read(path/'summary.json')
            else:
                r=evaluate(run,path,batch)
                item=enhance(r,read(path/'scores.json'),articles)
                m=item['metrics']
                cost=read(path/'cost.json')
                m['latency_s']=cost['seconds_per_request']
                m['batch_s']=cost['batch_seconds']
                m['virtual_tokens']=32 if method in WEIGHTS else 0
                m['text_tokens']=m['input_tokens']-m['virtual_tokens']
                save(path/'summary.json',item)
            results[name][str(b)]=item
            print('validation',b,name,method,'J',round(item['metrics']['J'],5),
                  'elapsed',round(perf_counter()-start,1),flush=True)
    summary={k:dict(budgets={b:d['metrics'] for b,d in v.items()},macro=macro(list(v.values())))
             for k,v in results.items()}
    save(D/'complete.json',dict(results=summary,completed_ns=time_ns(),**run.frozen()))
    print('validation complete',{k:round(v['macro']['J'],5) for k,v in summary.items()},flush=True)
