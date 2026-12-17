from time import perf_counter,time_ns
from m4.generate import render
from .common import *
from .initial import get_scores
from .proposals import meta, normalized, reason, rank, objective


def propose(run,arm,it,history,path):
    msg=meta(arm,history)
    ids=run.tok.encode(render(run.tok,msg),add_special_tokens=False)
    record=read(path) if path.exists() else dict(messages=msg,input_tokens=len(ids),samples=[])
    assert record['messages']==msg and record['input_tokens']==len(ids)
    samples=record['samples']
    seen={normalized(x['prompt']) for x in history}
    chosen=[x['prompt'] for x in samples if not x['rejected']]
    seen.update(map(normalized,chosen))
    titles=[a['title'] for a in run.articles.values()]

    while len(chosen)<C['new_candidates']:
        offset=len(samples)
        block,within=divmod(offset,C['samples_per_batch'])
        if block>=C['max_batches']:
            raise RuntimeError(f'Finite proposal budget exhausted at {arm}/{it}')
        n=min(C['new_candidates']-len(chosen),C['samples_per_batch']-within)
        seed=C['sample_seed']+100*it+offset
        outputs=run.d.gen([ids]*n,C['sample_cap'],temperature=C['temperature'],seed=seed,share=False)
        for j,g in enumerate(outputs):
            raw=run.tok.decode(g,skip_special_tokens=True)
            text=raw.strip().strip('"“”').strip()
            length=len(run.tok.encode(text,add_special_tokens=False))
            bad=reason(text,length,seen,titles,g[-1] in run.d.eos)
            samples.append(dict(seed=seed,index=j,block=block+1,batch_size=n,raw=raw,prompt=text,
                                rejected=bad,generated_token_ids=g,instruction_tokens=length,generated_tokens=len(g)))
            if not bad:
                chosen.append(text)
                seen.add(normalized(text))
        save(path,record)
    return chosen,record


def search(run,tr,seeds):
    paths=[ROOT/'phase25.yaml',*sorted((ROOT/'phase25').glob('*.py')),
           ROOT/'phase2/decoder.py',ROOT/'phase2/prompts.py',ROOT/'phase2/evaluation.py',
           ROOT/'m4/feedback.py',ROOT/'phase15/selection.py',*SOFT.values()]
    lock(OUT/'search_hashes.json',{str(p.relative_to(ROOT)):digest(p.read_bytes()) for p in paths
         if p.name not in ('validation.py','verify.py','plot.py','infer.py','test_phase25.py','report.py')})
    histories={a:list(seeds if switches[0] else seeds[:2]) for a,switches in ARMS.items()}
    for it in range(1,C['iterations']+1):
        for arm,h in histories.items():
            f=OUT/arm/str(it)
            f.mkdir(parents=True,exist_ok=True)
            if (f/'round.json').exists():
                h.extend(read(f/'round.json')['candidates'])
                continue
            start=perf_counter()
            proposed,rec=propose(run,arm,it,h,f/'optimizer.json')
            print(arm,it,'sampled',len(rec['samples']),'context',rec['input_tokens'],flush=True)
            reused=[key(p) for p in proposed if (folder(p)/'record.json').exists()]
            candidates=get_scores(run,tr,proposed)
            h.extend(candidates)
            winner=rank(arm,h)[0]
            obj=objective(arm,winner)
            out=dict(arm=arm,iteration=it,candidates=candidates,best=winner,objective=obj,
                     rejected=sum(bool(x['rejected']) for x in rec['samples']),cache_hits=reused,
                     optimizer_input=len(rec['samples'])*rec['input_tokens'],
                     optimizer_output=sum(x['generated_tokens'] for x in rec['samples']),
                     elapsed=perf_counter()-start,nli_unique_so_far=run.fb.classifier.pair_count,
                     nli_requested_so_far=run.fb.classifier.requested,**run.frozen())
            save(f/'round.json',out)
            print(arm,it,'best',round(obj,5),'raw',round(winner['metrics']['J'],5),'seconds',round(out['elapsed'],1),flush=True)
    winners={a:rank(a,h)[0] for a,h in histories.items()}
    for arm,w in winners.items():
        save(OUT/arm/'best.json',w)
        (OUT/arm/'best.txt').write_text(w['prompt']+'\n')
    save(OUT/'locked.json',dict(winners=winners,locked_ns=time_ns(),**run.frozen()))
    print('locked training results',flush=True)
