import argparse, time, random
from pathlib import Path
import torch
from phase4.common import split,ordered,B,ROOT,save,read,digest,save_rows,lock
from phase25.runtime import Run
from phase25.metrics import evaluate
from m4.generate import render
from final_project_M3.src.common import PREDICTION_FIELDS
from final_project_M3.src.token_budget import check_completion
from .direct import message

P=ROOT/'phase6'
OUT=P/'results'
SEED=53006

def manifest(a):
    d=random.Random(SEED).sample(sorted(a),56)
    assert len(a)==len(set(d))==56
    groups=dict(pilot=d[:8],select=d[8:20],confirm=d[20:])
    lock(P/'split.json',dict(seed=SEED,groups=groups,budgets=B,
          criterion='max select macro mean pair J, then min total tokens, then ID'))
    return groups

def raw(run,rows,mode):
    tok=run.tok
    prompts=[render(tok,message(run.articles[r['doc_id']],r,mode=='compact')) for r in rows]
    inputs=[tok.encode(p,add_special_tokens=False) for p in prompts]
    cap=rows[0]['budget_tokens']-3
    outs=run.d.gen(inputs,cap,share=False)
    result=[]
    for r,p,x,g in zip(rows,prompts,inputs,outs,strict=True):
        assert all(s not in tok.decode(g,skip_special_tokens=False) for s in ['<think>','</think>'])
        text=tok.decode(g,skip_special_tokens=True)
        meta=dict(prompt_sha256=digest(p.encode()),input_tokens=len(x),generated_token_ids=g,
                  generated_tokens=len(g),generation_calls=1,generation_cap=cap,enable_thinking=False,
                  finish_reason='eos' if g[-1] in run.d.eos else 'cap',
                  output_tokens=check_completion(tok,text,r['budget_tokens'],[],r['request_id']))
        result.append(dict({k:r[k] for k in PREDICTION_FIELDS},method=mode,generated_text=text,generation_metadata=meta))
    return result

@torch.inference_mode()
def main(argv=None,run=None):
    parser=argparse.ArgumentParser()
    parser.add_argument('stage',choices=['pilot','select','confirm'])
    parser.add_argument('modes',nargs='+')
    args=parser.parse_args(argv)
    a,requests=split('train')
    docs=manifest(a)[args.stage]
    print('start',args.stage,args.modes,torch.cuda.get_device_name(),flush=True)
    if args.stage!='pilot':
        plan=read(P/(args.stage+'.json'))
        assert args.modes==plan['methods']
        for f,h in plan['files'].items():assert digest((P/f).read_bytes())==h
        args.modes.append('lead')
    articles={d:a[d] for d in docs}
    if run is None:
        run=Run(articles)
    else:
        run.articles=run.fb.articles=articles
        run.fb.classifier.cache.clear()
    print(run.frozen())
    for mode in args.modes:
        for b in B:
            for start in range(0,len(docs),12):
                rows=[r for r in ordered(requests,docs[start:start+12]) if r['budget_tokens']==b]
                folder=OUT/args.stage/mode/str(b)/str(start)
                folder.mkdir(parents=True,exist_ok=True)
                if (folder/'done.json').exists():continue
                t=time.perf_counter()
                path=folder/'predictions.jsonl'
                if not path.exists():
                    if mode in ('direct','compact'):
                        preds=raw(run,rows,mode)
                    else:
                        from .compose import compose
                        preds=compose(run,rows,mode,folder)
                    save_rows(path,preds)
                gen=time.perf_counter()-t
                m=evaluate(run,folder,rows)['metrics']
                info=dict(**run.frozen(),generation_seconds=gen,elapsed=time.perf_counter()-t)
                save(folder/'done.json',info)
                print(args.stage,mode,b,start,{k:round(m[k],4) for k in ['J','FEC','BEC','EG','completeness','unfinished','generated_tokens']},round(info['elapsed'],1),flush=True)

    return run

if __name__=='__main__':main()
