from time import perf_counter
import torch
from phase2.prompts import SEEDS
from .common import *
from .runtime import Run
from .generation import full_batch
from .metrics import aggregate,evaluate

START=[*SEEDS,INIT.strip(),H3]


def get_scores(run,tr,prompts):
    start=perf_counter()
    assert len(set(prompts))==len(prompts)
    for prompt in prompts:
        f=folder(prompt)
        f.mkdir(parents=True,exist_ok=True)
        lock(f/'instruction.json',dict(prompt=prompt))
    for b in B:
        rows=subset(tr,b)
        todo=[p for p in prompts if not (folder(p)/str(b)/'predictions.jsonl').exists()]
        if todo:
            outputs=run.hard(rows,todo)
            for p,v in zip(todo,outputs,strict=True):
                path=folder(p)/str(b)
                path.mkdir(exist_ok=True)
                save_rows(path/'predictions.jsonl',v)
            print('generated',b,len(todo)*len(rows),round(perf_counter()-start,1),flush=True)
    items=[]
    for p in prompts:
        f=folder(p)
        if not (f/'record.json').exists():
            parts={str(b):evaluate(run,f/str(b),subset(tr,b)) for b in B}
            combined=aggregate(parts)
            item=dict(id=key(p),prompt=p,instruction_tokens=len(run.tok.encode(p,add_special_tokens=False)),
                      metrics=combined['metrics'],budgets={k:v['metrics'] for k,v in parts.items()})
            save(f/'record.json',item)
        items.append(read(f/'record.json'))
    print('complete',round(perf_counter()-start,1),[round(x['metrics']['J'],5) for x in items],flush=True)
    return items


def sanity(run,tr):
    probe=OUT/'diagnostics/sanity'
    if (probe/'passed.json').exists():
        return
    run.prefix(subset(tr,150)[:2]+subset(tr,300)[:2])
    checks={}
    for b in B:
        rows=subset(tr,b)[:2]
        path=probe/str(b)
        path.mkdir(exist_ok=True,parents=True)
        preds=run.hard(rows,[H3])[0]
        save_rows(path/'predictions.jsonl',preds)
        info=evaluate(run,path,rows)
        checks[str(b)]=info['metrics']
        print('sanity',b,info['metrics'],flush=True)
    run.d.cache_prefixes([])

    x,y=[full_batch(run,subset(tr,150)[:2],k) for k in ('E0','E0-ID')]
    assert [p['generation_metadata']['generated_token_ids'] for p in x]==[p['generation_metadata']['generated_token_ids'] for p in y]
    save_rows(probe/'soft.jsonl',x)
    save_rows(probe/'discrete.jsonl',y)
    save(probe/'passed.json',dict(checks=checks,e0_identity=True,**run.frozen()))
    print('sanity passed',flush=True)


def initial(run,tr):
    sanity(run,tr)
    run.d.cache_prefixes([])
    for b in B:
        rows=subset(tr,b)
        path=OUT/'E0-Text-train'/str(b)
        path.mkdir(exist_ok=True,parents=True)
        if not (path/'predictions.jsonl').exists():
            preds=full_batch(run,rows,'E0-Text')
            save_rows(path/'predictions.jsonl',preds)
        result=evaluate(run,path,rows)
        print('E0-Text train',b,result['metrics']['J'],flush=True)
    run.prefix(tr)
    items=get_scores(run,tr,START)
    lock(OUT/'seeds.json',items)
    return items


@torch.inference_mode()
def main():
    a,tr,_=dataset()
    run=Run({r['doc_id']:a[r['doc_id']] for r in tr})
    initial(run,tr)
    save(OUT/'diagnostics/initial.json',run.frozen())


if __name__=='__main__':
    main()
