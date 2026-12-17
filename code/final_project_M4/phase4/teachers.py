import torch
from collections import Counter
from phase3.engine import Runtime
from phase25.metrics import evaluate
from phase15.selection import pair_weights,choose,ORDER
from phase3.verify import Replay
from .common import *


def folder(n,b):
    return D/'teachers'/n.replace(' ','_')/str(b)


def reusable(n,b):
    name=n.replace(' ','_')
    files=[ROOT/'results_3'/stage/name/str(b)/'predictions.jsonl' for stage in ['offline','validation']]
    if b in (150,300):
        files.append(ROOT/'results_2_5/validation'/str(b)/name/'predictions.jsonl')
    if b==300 and n in ['M3','Strong V2','Strong V1']:
        files.append(ROOT/({'M3':'results/m3.jsonl','Strong V2':'results/strong_v2.jsonl',
                            'Strong V1':'results_2/validation/strong_v1/predictions.jsonl'}[n]))
    return files


def collect(run,audit,req,n,b):
    root=folder(n,b)
    root.mkdir(exist_ok=True,parents=True)
    cached={}
    sources={}
    for path in reusable(n,b):
        preds=score.read_jsonl(path)
        sources[str(path.relative_to(ROOT))]=dict(sha256=digest(path.read_bytes()),count=len(preds))
        for x in preds:
            assert x['request_id'] not in cached
            cached[x['request_id']]=x
    byid={x['request_id']:x for x in req}
    for rid,x in cached.items():
        r=byid[rid]
        aligned([x],[r])
        audit.check_row(x,r,n,None)
    new=[x for x in req if x['request_id'] not in cached]
    assert len(new)%2==0
    batch=C['teacher_chunk']
    preds=cached.copy()
    chunks=[]
    for i in range(0,len(new),batch):
        part=new[i:i+batch]
        assert all(x['pair_id']==y['pair_id'] for x,y in zip(part[::2],part[1::2]))
        p=root/f'chunk{i}'
        p.mkdir(exist_ok=True)
        f=p/'predictions.jsonl'
        if not f.exists():
            out,t=run.timed(part,n,p)
            save(p/'cost.json',dict(**t,**cost(out)))
            save_rows(f,out)
        outputs=aligned(score.read_jsonl(f),part)
        preds.update({x['request_id']:x for x in outputs})
        chunks.append(read(p/'cost.json'))
        print('teacher',n,b,i+len(part),'/',len(new),round(chunks[-1]['batch_seconds'],2),flush=True)
    rows=[preds[r['request_id']] for r in req]
    if not (root/'predictions.jsonl').exists():save_rows(root/'predictions.jsonl',rows)
    assert score.read_jsonl(root/'predictions.jsonl')==rows
    lock(root/'cost.json',dict(cached=len(cached),new=len(new),sources=sources,chunks=chunks,**cost(rows)))
    result=evaluate(run,root,req)
    print('scored',n,b,len(cached),'cached',round(result['metrics']['J'],5),flush=True)


def targets(size):
    _,tr=group(size)
    pairs={}
    labels=[]
    for b in B:
        rs=subset(tr,b)
        all_scores={k:read(folder(n,b)/'result.json')['pairs'] for k,n in zip(ORDER,TEACH)}
        mapped={k:{x['request_id']:x for x in score.read_jsonl(folder(n,b)/'predictions.jsonl')} for k,n in zip(ORDER,TEACH)}
        winners=choose(all_scores,[x['pair_id'] for x in rs[::2]])
        for r in rs:
            pid=r['pair_id']
            w=winners[pid]
            labels.append(mapped[w][r['request_id']])
            pairs[pid]=dict(doc=r['doc_id'],budget=b,winner=w,teachers={k:x[pid]['J'] for k,x in all_scores.items()},**all_scores[w][pid])
    weights=pair_weights(pairs)
    assert abs(mean(weights.values())-1)<1e-8 and all(p['generated_text'].strip() for p in aligned(labels,tr))
    root=D/'soft'/str(size)
    root.mkdir(exist_ok=True,parents=True)
    lock(root/'selection.json',dict(pairs=pairs,weights=weights,counts=dict(Counter(x['winner'] for x in pairs.values()))))
    save_rows(root/'targets.jsonl',labels)
    print('targets',size,Counter(x['winner'] for x in pairs.values()),mean(x['J'] for x in pairs.values()))


@torch.inference_mode()
def main():
    a,tr=group(56)
    pin('teachers',[P/'teachers.py',ROOT/'phase15/selection.py',ROOT/'phase3/engine.py',ROOT/'phase25/metrics.py'])
    run=Runtime(a)

    import os
    check=Replay.__new__(Replay)
    check.a,check.tr,check.tok,check.suffix,check.eos,check.total=a,tr,run.tok,run.d.suffix,run.d.eos,0
    check.stream=open(os.devnull,'w')
    check.relative='cache_audit'
    start=perf_counter()
    for b in B:
        for n in TEACH:
            collect(run,check,subset(tr,b),n,b)
    for n in SIZES:targets(n)
    save(D/'teachers/complete.json',dict(seconds=perf_counter()-start,checked_cache=check.total,**run.frozen()))

if __name__=='__main__':main()
