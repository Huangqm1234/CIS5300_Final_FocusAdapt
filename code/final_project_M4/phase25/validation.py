from time import perf_counter
from m4.generate import render
from final_project_M3.src import plan_generate, simple_baseline as simple, token_budget
from final_project_M3.src.common import PREDICTION_FIELDS
from phase2.evaluation import tokens
from .common import *
from .generation import full_batch, continuation
from .metrics import evaluate,aggregate

BASE=['Simple','Strong V1','Strong V2','M3','E0','E0-Text','E3','E4','H3']


def simple_batch(run,requests):
    
    tok = run.tok
    rows=[dict({k:r[k] for k in PREDICTION_FIELDS},method='simple',topic_sections={},
               generation_metadata=dict(mode='strict',topics={},input_tokens=0,generated_tokens=0)) for r in requests]
    plans=[simple.section_plan(r,run.articles[r['doc_id']],tok,'strict') for r in requests]
    for i in range(max(map(len,plans))):
        current=[]
        for r,ps,original in zip(rows,plans,requests,strict=True):
            if i>=len(ps):
                continue
            p=ps[i]
            future=[x['heading'] for x in ps[i+1:]]
            prefix='\n\n'.join(r['topic_sections'].values())
            p.update(token_budget.body_allowance(tok,r['budget_tokens'],p['target_tokens'],prefix,p['heading'],future,r['request_id']))
            text=render(tok,simple.build_messages(original,run.articles[r['doc_id']],p,'strict'))
            current.append((r,p,future,text,tokens(tok,text)))
        gen=run.d.gen([x[-1] for x in current],max(p['generation_cap'] for _,p,*_ in current),share=False)
        for (r,p,future,text,ids),raw in zip(current,gen,strict=True):
            g=raw[:p['generation_cap']]
            body=tok.decode(g,skip_special_tokens=True).strip()
            assert '<think>' not in tok.decode(g,skip_special_tokens=False)
            meta=r['generation_metadata']
            info=dict(generated_token_ids=g,input_tokens=len(ids),generated_tokens=len(g),enable_thinking=False,
                      finish_reason='eos' if g[-1] in run.d.eos else 'cap',prompt_sha256=digest(text.encode()))
            r['topic_sections'][p['topic_id']]=p['heading']+body
            r['generated_text']='\n\n'.join(r['topic_sections'].values())
            meta['topics'][p['topic_id']]={**p,**info}
            for k in ('input_tokens','generated_tokens'):
                meta[k]+=info[k]
            meta['output_tokens']=token_budget.check_completion(tok,r['generated_text'],r['budget_tokens'],future,r['request_id'])
    for row in rows:
        meta=row['generation_metadata']
        meta['finish_reason']='cap' if any(
            g['finish_reason']=='cap' for g in meta['topics'].values()) else 'eos'
    score.validate_inputs(rows,[])
    return rows


def plan_batch(run,requests,path):
    prompts=plan_generate.load_prompts()
    def msg(r,p=None):
        return plan_generate.build_messages(r,run.articles[r['doc_id']],run.tok,prompts,C['plan_cap'],p)
    planfile=path/'plans.json'
    if not planfile.exists():
        plans=continuation(run,[msg(r) for r in requests],C['plan_cap'],'plan')
        save(planfile,plans)
    plans=read(planfile)
    rows=full_batch(run,requests,'M3',[msg(r,p[0]) for r,p in zip(requests,plans,strict=True)])
    for r,(text,meta) in zip(rows,plans,strict=True):
        r.update(plan=text,planning_metadata=meta)
    return rows


def validate(run,articles,requests):
    locked=read(OUT/'locked.json')
    winners=locked['winners']
    assert list(winners)==list(ARMS)
    run.articles=run.fb.articles=articles
    run.d.cache_prefixes([])
    run.fb.classifier.cache.clear()
    hard={'H3':H3,**{k:x['prompt'] for k,x in winners.items()}}
    order=[*BASE,*ARMS,'E0-ID']
    summary={name:{} for name in order}
    for b in B:
        rows=subset(requests,b)
        for name in order:
            start=perf_counter()
            ident=key(hard[name]) if name in hard else name.replace(' ','_')
            path=OUT/'validation'/str(b)/ident
            path.mkdir(parents=True,exist_ok=True)
            dest=path/'predictions.jsonl'
            if not dest.exists():
                if name=='Simple':
                    preds=simple_batch(run,rows)
                elif name=='M3':
                    preds=plan_batch(run,rows,path)
                elif name in hard:
                    preds=run.hard(rows,[hard[name]])[0]
                else:
                    preds=full_batch(run,rows,name)
                save_rows(dest,preds)
            assert dest.stat().st_mtime_ns>=locked['locked_ns']
            data=evaluate(run,path,rows)
            summary[name][str(b)]=data
            print('validation',b,name,round(data['metrics']['J'],5),'s',round(perf_counter()-start,1),flush=True)
    comparison={k:aggregate(v) for k,v in summary.items()}
    save(OUT/'complete.json',dict(comparison=comparison,hard=hard,**run.frozen()))
    print('done', {k:round(v['metrics']['J'],5) for k,v in comparison.items()},flush=True)
