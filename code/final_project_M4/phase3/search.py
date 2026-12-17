from time import time_ns,perf_counter
import json
import torch
from m4.generate import render
from phase25.metrics import evaluate,macro
from phase25.proposals import FORMAT,reason,normalized
from phase2.prompts import METRICS
from .common import *
from .metrics import enhance,enrich,evidence
from .engine import Runtime

TASK="""Propose one generic content strategy for source-only explanations, improving the training objective across all four budgets. A writer must explain all required topics in order but give extra detail to the selected focus. The source, focus, headings, total length and format are fixed. Study the trade-off between finishing the last sections and preserving facts. Develop a new approach that works even at the shortest length. Do not mention history or any example."""
GUIDE="""The history is sorted by increasing objective. Objective = mean J + 0.10 done - 0.05 weak. Done is the fraction of substantive, sentence-complete sections. Missing lacks body text. Weak includes missing, empty, tiny, unsupported or duplicated bodies. Focus_done measures actual completion of the focus. Ended counts sections ending with punctuation. Raise done, focus_done and ended. Lower missing, weak and estimated cut rate. Length and use measure generated tokens and budget utilization. Each budget includes a weak training example with one-based focus position, per-section body tokens, shares and sentence endings. Design concrete editing advice, not metric names."""


def candidate_dir(p,b):
    return trainpath('C1',b) if p==H5 else D/'search'/'train'/key(p)/str(b)


def record(run,tr,p):
    parts={}
    for b in B:
        path=candidate_dir(p,b)
        if not (path/'result.json').exists():
            evaluate(run,path,subset(tr,b))
        parts[str(b)]=enrich(path,run.articles)
        save(D/'search'/'signals'/f'{key(p)}_{b}.json',parts[str(b)])
    return dict(prompt=p,id=key(p),instruction_tokens=len(run.tok.encode(p,add_special_tokens=False)),
                metrics=macro(list(parts.values())),budgets={k:v['metrics'] for k,v in parts.items()},
                feedback={k:evidence(v) for k,v in parts.items()})


def rank(history):
    return sorted(history,key=lambda item:-item['metrics']['J_search'])


def meta(history):
    lines=[TASK,METRICS,GUIDE]
    for x in reversed(rank(history)[:CFG['top_k']]):
        row=dict(strategy=x['prompt'],objective=round(x['metrics']['J_search'],6),diagnostics=x['feedback'])
        lines.append(json.dumps(row,ensure_ascii=False,separators=(',',':')))
    lines.append(FORMAT)
    return [dict(role='user',content='\n\n'.join(lines))]


def propose(run,history,it,path):
    conversation=meta(history)
    ids=run.tok.encode(render(run.tok,conversation),add_special_tokens=False)
    opt=read(path) if path.exists() else dict(messages=conversation,input_tokens=len(ids),samples=[])
    assert opt['messages']==conversation
    samples=opt['samples']
    accepted=[x['prompt'] for x in samples if not x['rejected']]
    seen={normalized(x['prompt']) for x in history}|set(map(normalized,accepted))
    titles=[x['title'] for x in run.articles.values()]
    while len(accepted)<CFG['candidates']:
        offset=len(samples)
        if offset>=CFG['max_draws']:
            raise ValueError('Finite proposal budget exhausted')
        n=min(CFG['candidates']-len(accepted),CFG['max_draws']-offset)
        seed=CFG['sample_seed']+100*it+offset
        draws=run.d.gen([ids]*n,CFG['sample_cap'],temperature=CFG['temperature'],seed=seed,share=False)
        for j,g in enumerate(draws):
            raw=run.tok.decode(g,skip_special_tokens=True)
            text=raw.strip().strip('"“”').strip()
            length=len(run.tok.encode(text,add_special_tokens=False))
            bad=reason(text,length,seen,titles,g[-1] in run.d.eos)
            samples.append(dict(seed=seed,index=j,batch_size=n,raw=raw,prompt=text,rejected=bad,
                    generated_token_ids=g,generated_tokens=len(g),instruction_tokens=length))
            if not bad:
                accepted.append(text)
                seen.add(normalized(text))
        save(path,opt)
    return accepted,opt


def optimize(run,tr):
    root=D/'search'
    (root/'signals').mkdir(exist_ok=True,parents=True)
    run.prefix(tr)
    seed=record(run,tr,H5)
    lock(root/'seed.json',seed)
    history=[seed]
    print('C5 seed',seed['metrics']['J'],seed['metrics']['J_search'],flush=True)
    for it in range(1,CFG['iterations']+1):
        path=root/str(it)
        path.mkdir(exist_ok=True)
        if (path/'round.json').exists():
            history.extend(read(path/'round.json')['candidates'])
            continue
        tic=perf_counter()
        texts,opt=propose(run,history,it,path/'optimizer.json')
        print('C5',it,'sampled',len(opt['samples']),'context',opt['input_tokens'],flush=True)
        for b in B:
            rows=subset(tr,b)
            todo=[p for p in texts if not (candidate_dir(p,b)/'predictions.jsonl').exists()]
            if todo:
                for p,outputs in zip(todo,run.hard(rows,todo),strict=True):
                    dest=candidate_dir(p,b)
                    dest.mkdir(exist_ok=True,parents=True)
                    lock(dest/'instruction.json',dict(prompt=p))
                    save_rows(dest/'predictions.jsonl',outputs)
            print('C5',it,'generated',b,round(perf_counter()-tic,1),flush=True)
        candidates=[record(run,tr,p) for p in texts]
        history.extend(candidates)
        winner=rank(history)[0]
        save(path/'round.json',dict(iteration=it,candidates=candidates,best=winner,
            optimizer_input=opt['input_tokens']*len(opt['samples']),
            optimizer_output=sum(x['generated_tokens'] for x in opt['samples']),
            seconds=perf_counter()-tic,**run.frozen()))
        print('C5',it,'train J',[round(x['metrics']['J'],5) for x in candidates],
              'best',winner['id'],round(winner['metrics']['J_search'],5),round(perf_counter()-tic,1),flush=True)
    winner=rank(history)[0]
    save(root/'best.json',winner)
    (root/'best.txt').write_text(winner['prompt']+'\n')
    return winner


@torch.inference_mode()
def main():
    a,tr,val=dataset()
    pin('search',['phase3/'+x+'.py' for x in ('search','metrics','engine','common','validation')]+
                 ['phase25/proposals.py','phase25/metrics.py','phase25/runtime.py','phase2/decoder.py'])
    run=Runtime({r['doc_id']:a[r['doc_id']] for r in tr})
    if not (D/'locked.json').exists():
        best=optimize(run,tr)
        save(D/'locked.json',dict(locked_ns=time_ns(),C5=best['prompt'],C1=H5,C3_system=C3_SYS,
             checkpoints={k:digest(p.read_bytes()) for k,p in WEIGHTS.items()},
             route=read(D/'route.json')['chosen'],**run.frozen()))
    print('all choices locked, starting validation',flush=True)
    from .validation import validate
    validate(run,{r['doc_id']:a[r['doc_id']] for r in val},val)


if __name__=='__main__':
    main()
