import torch
from phase25 import proposals
from phase25.search import propose
from phase25.initial import START
from phase25.metrics import aggregate,evaluate
from phase25.common import C as HCFG
from phase3.engine import Runtime
from .common import *


def folder(size,p):
    return D/'hard'/str(size)/'candidates'/key(p)


def configure(size):

    proposals.B=B
    proposals.folder=lambda p:folder(size,p)
    proposals.TASK=proposals.TASK.replace('all four or five topics','all required topics').replace(
        'BOTH 150 and 300 tokens','150, 250, 300 and 500 tokens')
    assert all(C['hard'][k]==HCFG[k] for k in C['hard'] if k in HCFG)


def cached(size,p,b):
    paths=[]
    if size==56:
        paths.append(folder(32,p)/str(b)/'predictions.jsonl')
    if b in (150,300):
        paths.extend([ROOT/'results_2_5/train'/key(p)/str(b)/'predictions.jsonl',
                      ROOT/'results_2_5/validation'/str(b)/key(p)/'predictions.jsonl'])
    if p==H5:
        paths.extend([ROOT/'results_3/offline/C1'/str(b)/'predictions.jsonl',
                      ROOT/'results_3/validation/C1'/str(b)/'predictions.jsonl'])
    if b==300:paths.append(ROOT/'results_2/train'/key(p)/'predictions.jsonl')
    out={}
    for path in paths:
        if path.exists():
            for x in score.read_jsonl(path):
                out.setdefault(x['request_id'],(x,str(path.relative_to(ROOT))))
    return out


def score_all(run,size,tr,texts):
    for p in texts:
        f=folder(size,p)
        f.mkdir(parents=True,exist_ok=True)
        lock(f/'instruction.json',dict(prompt=p))
    block=C['hard']['articles_per_block']*2
    stores={(p,b):cached(size,p,b) for p in texts for b in B}
    blocks=list(range(0,2*size,block))
    for i in blocks:
        def rows(b):
            return subset(tr,b)[i:i+block]
        def chunk(p,b):
            return folder(size,p)/str(b)/f'part_{i}.jsonl'
        active=False
        for b in B:
            needed={}
            batch=rows(b)
            for p in texts:
                if chunk(p,b).exists():continue
                prev=stores[p,b]
                missing=tuple(j for j,r in enumerate(batch) if r['request_id'] not in prev)
                assert all(j^1 in missing for j in missing)
                needed.setdefault(missing,[]).append(p)
            for idx,group_prompts in needed.items():
                group_rows=[batch[j] for j in idx]
                if idx and not active:
                    run.prefix([r for bb in B for r in rows(bb)])
                    active=True
                t=perf_counter()
                outputs=run.hard(group_rows,group_prompts) if idx else [[] for _ in group_prompts]
                dt=perf_counter()-t
                for p,new in zip(group_prompts,outputs,strict=True):
                    prev=stores[p,b]
                    data={x['request_id']:x for x in new}
                    src={}
                    for r in batch:
                        k=r['request_id']
                        if k not in data:
                            x,origin=prev[k]
                            from phase2.prompts import messages
                            from m4.generate import render
                            msg=messages(run.articles[r['doc_id']],r,p)
                            assert x['generation_metadata']['prompt_sha256']==digest(render(run.tok,msg).encode())
                            data[k]=x
                            src[k]=origin
                    path=chunk(p,b)
                    path.parent.mkdir(exist_ok=True)
                    save(path.with_suffix('.json'),dict(reused=src,new=len(new),seconds_share=dt/len(group_prompts),**cost(new)))
                    save_rows(path,aligned([data[r['request_id']] for r in batch],batch))
        print('H5',size,'generated articles',min(size,(i+block)//2),flush=True)
    out=[]
    for p in texts:
        f=folder(size,p)
        if not (f/'record.json').exists():
            parts={}
            for b in B:
                path=f/str(b)
                rows=[x for i in blocks for x in score.read_jsonl(path/f'part_{i}.jsonl')]
                save_rows(path/'predictions.jsonl',aligned(rows,subset(tr,b)))
                parts[str(b)]=evaluate(run,path,subset(tr,b))
            item=dict(id=key(p),prompt=p,instruction_tokens=len(run.tok.encode(p,add_special_tokens=False)),
                      metrics=aggregate(parts)['metrics'],budgets={k:v['metrics'] for k,v in parts.items()})
            save(f/'record.json',item)
        out.append(read(f/'record.json'))
    return out


def fit(run,size):
    configure(size)
    a,tr=group(size)
    run.articles=run.fb.articles=a
    root=D/'hard'/str(size)
    if (root/'best.json').exists():return read(root/'best.json')
    hist=[]
    for it in range(6):
        f=root/str(it)
        f.mkdir(parents=True,exist_ok=True)
        if not (f/'round.json').exists():
            start=perf_counter()
            if it:
                texts,rec=propose(run,'H5',it,hist,f/'optimizer.json')
                samples=rec['samples']
                optimizer_in=rec['input_tokens']*len(samples)
            else:
                texts=START
                samples=[]
                optimizer_in=0
            print('H5',size,'round',it,'sampling',len(samples),flush=True)
            candidates=score_all(run,size,tr,texts)
            best=proposals.rank('H5',hist+candidates)[0]
            save(f/'round.json',dict(iteration=it,candidates=candidates,best=best,seconds=perf_counter()-start,
                 rejected=sum(bool(x['rejected']) for x in samples),optimizer_input=optimizer_in,
                 optimizer_output=sum(x['generated_tokens'] for x in samples),**run.frozen()))
        info=read(f/'round.json')
        hist.extend(info['candidates'])
        print('H5',size,'round',it,'J',[round(x['metrics']['J'],6) for x in info['candidates']],
              'best',info['best']['id'],round(info['best']['metrics']['J'],6),round(info['seconds'],1))
    winners=proposals.rank('H5',hist)[:5]
    save(root/'top5.json',winners)
    (root/'best.txt').write_text(winners[0]['prompt']+'\n')
    save(root/'best.json',winners[0])
    return winners[0]


@torch.inference_mode()
def main():
    (D/'logs').mkdir(exist_ok=True,parents=True)
    pin('hard',[P/'hard.py',*(ROOT/'phase25'/f'{x}.py' for x in ['search','initial','proposals','runtime','metrics']),
                ROOT/'phase2/prompts.py',ROOT/'phase2/decoder.py'])
    run=Runtime(group(32)[0])
    winners={str(n):fit(run,n) for n in SIZES}
    save(D/'hard/complete.json',dict(winners=winners,**run.frozen()))

if __name__=='__main__':main()
