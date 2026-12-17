from statistics import mean
from time import time_ns,perf_counter
from collections import Counter
import torch
from phase25.metrics import evaluate
from phase15.selection import choose,pair_weights
from .common import *
from .engine import Runtime


def cache(name,b,requests):
    if name=='C1' and b in (150,300):
        p=P25/'train'/key(H5)/str(b)/'predictions.jsonl'
    elif name in TEACHERS[:-1] and b==300:
        p=ROOT/'results/teacher.jsonl' if name=='M3' else ROOT/'results_1_5/teachers'/(name.lower().replace(' ','_')+'.jsonl')
    else:
        return [],None
    rows=score.read_jsonl(p)
    aligned(rows,requests[:len(rows)])
    normalize(rows)
    return rows,str(p.relative_to(ROOT))


def normalize(rows):
    
    changed=False
    for row in rows:
        meta=row['generation_metadata']
        if 'topics' in meta and 'finish_reason' not in meta:
            meta['finish_reason']='cap' if any(t['finish_reason']=='cap' for t in meta['topics'].values()) else 'eos'
            changed=True
    return changed


def prepare(run,requests,name,b):
    path=trainpath(name,b)
    path.mkdir(exist_ok=True,parents=True)
    pred=path/'predictions.jsonl'
    if not pred.exists():
        old,src=cache(name,b,requests)
        new,elapsed=[],{}
        if len(old)<len(requests):
            new,elapsed=run.timed(requests[len(old):],name,path)
        save(path/'cost.json',dict(cached=len(old),origin=src,new=len(new),**elapsed))
        save_rows(pred,old+new)
    elif name=='Simple':
        rows=score.read_jsonl(pred)
        if normalize(rows):
            save_rows(pred,rows)
    result=evaluate(run,path,requests)
    print('offline',name,b,round(result['metrics']['J'],5),read(path/'cost.json')['new'],'new',flush=True)
    return result


def route(splits):
    settings=[dict(low=n,high=n,threshold=150) for n in ('C0','C1')]
    settings.extend(dict(low=x,high=y,threshold=t) for t in CFG['route_thresholds'] for x,y in [('C0','C1'),('C1','C0')])
    records=[]
    for rule in settings:
        scores={str(b):splits[routed(rule,b)][str(b)] for b in B}
        records.append(dict(rule=rule,by_budget=scores,J=mean(scores.values())))
    return dict(records=records,chosen=max(records,key=lambda r:r['J'])['rule'])


def routing(run,tr):
    docs=read(D/'manifest.json')['routing']
    splits={k:{} for k in ('C0','C1','C2')}
    for b in B:
        group=subset(tr,b)
        internal=[r for r in group if r['doc_id'] in docs]
        for name in splits:
            r=prepare(run,group if name=='C1' else internal,name,b)
            splits[name][str(b)]=mean(r['pairs'][p['pair_id']]['J'] for p in internal[::2])
    if not (D/'route.json').exists():
        save(D/'route.json',dict(articles=docs,scores=splits,**route(splits),locked_ns=time_ns()))
    assert route(splits)['chosen']==read(D/'route.json')['chosen']
    print('locked router',read(D/'route.json')['chosen'],flush=True)


def select(tr):
    all_pairs={}
    targets=[]
    for b in B:
        rows=subset(tr,b)
        data={k:read(trainpath(k,b)/'result.json')['pairs'] for k in TEACHERS}
        preds={k:aligned(score.read_jsonl(trainpath(k,b)/'predictions.jsonl'),rows) for k in TEACHERS}
        for i in range(0,len(rows),2):
            pid=rows[i]['pair_id']
            best=max(TEACHERS,key=lambda k:data[k][pid]['J'])
            all_pairs[pid]=dict(winner=best,scores={k:p[pid]['J'] for k,p in data.items()},budget=b,
                                doc=rows[i]['doc_id'],**data[best][pid])
            targets.extend(preds[best][i:i+2])
    assert all(x['generated_text'].strip() for x in aligned(targets,tr))
    weights=pair_weights(all_pairs)
    return targets,dict(pairs=all_pairs,weights=weights,counts=dict(Counter(p['winner'] for p in all_pairs.values())))


@torch.inference_mode()
def main():
    a,tr,_=dataset()
    pin('offline',['phase3/'+n+'.py' for n in ('offline','common','engine')])
    run=Runtime({r['doc_id']:a[r['doc_id']] for r in tr})

    from .engine import encode
    for r in tr:
        original=condition('C1',r,a[r['doc_id']])
        assert original==condition('C2',r,a[r['doc_id']]) and str(original).count(H5)==1
        x,_,h=encode(run.tok,'C1',original,run.d.suffix)
        y,pos,h2=encode(run.tok,'C2',original,run.d.suffix)
        assert x==y[:pos]+y[pos+32:] and h==h2
    run.preload(['C0','C2'])
    assert torch.equal(run.vectors['C0'],run.vectors['C2'])
    routing(run,tr)
    for b in B:
        for name in TEACHERS[:-1]:
            prepare(run,subset(tr,b),name,b)
    targets,selection=select(tr)
    save_rows(D/'targets.jsonl',targets)
    lock(D/'selection.json',selection)
    save(D/'diagnostics/offline.json',run.frozen())
    print('targets',selection['counts'],flush=True)

if __name__=='__main__':
    main()
