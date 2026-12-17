from safetensors.torch import load_file
from final_project_M3.src.common import PREDICTION_FIELDS
from final_project_M3.src import strong_v1, strong_v2, strong_baseline, token_budget, thinking_plan
from m4.generate import render
from phase2.evaluation import tokens
from .common import *


def baseline_messages(method,r,a):
    if method=='Strong V1':
        return strong_v1.build_messages(r,a)
    msgs=strong_v2.build_messages(r,a)
    if method=='E0-Text':
        msgs[1]['content']+=INIT
    return msgs


def inputs(tok,conversation,suffix,method,thinking=False):
    t=render(tok,conversation,thinking=thinking)
    ids=tokens(tok,t)
    if method in SOFT or method=='E0-ID':
        assert ids[-len(suffix):]==suffix
        virtual=(tokens(tok,INIT)*2)[:32]
        ids=ids[:-len(suffix)]+virtual+suffix
    return ids,digest(t.encode())


def continuation(run,dialogs,cap,method):
    d=run.d
    plan=method=='plan'
    ids,hashes=zip(*(inputs(run.tok,msg,d.suffix,method,plan) for msg in dialogs))
    if method in SOFT:
        d.soft=load_file(str(SOFT[method]))['prompt'].to(device=d.device,dtype=d.model.dtype)
    try:
        gen=d.gen(ids,cap,share=False,**(dict(temperature='plan',seed=0) if plan else {}))
    finally:
        d.soft=None
    out=[]
    for g,x,ph in zip(gen,ids,hashes,strict=True):
        meta=dict(input_tokens=len(x),generated_tokens=len(g),generated_token_ids=g,enable_thinking=plan,
                  prompt_sha256=ph,generation_cap=cap,finish_reason='eos' if g[-1] in d.eos else 'cap')
        if plan:
            _,text,closed=thinking_plan.split_plan(run.tok,g)
            meta.update(thinking_closed=closed,plan_complete=closed and g[-1] in d.eos)
        else:
            text=run.tok.decode(g,skip_special_tokens=True)
            raw=run.tok.decode(g,skip_special_tokens=False)
            assert '<think>' not in raw and '</think>' not in raw
        out.append((text,meta))
    return out


def full_batch(run,requests,method,dialogs=None):
    if dialogs is None:
        dialogs=[baseline_messages(method,r,run.articles[r['doc_id']]) for r in requests]
    cap=strong_baseline.generation_cap(requests[0]['budget_tokens'])
    rows=[]
    for r,(text,info) in zip(requests,continuation(run,dialogs,cap,method),strict=True):
        info['output_tokens']=token_budget.check_completion(run.tok,text,r['budget_tokens'],[],r['request_id'])
        rows.append(dict({k:r[k] for k in PREDICTION_FIELDS},method=method,generated_text=text,generation_metadata=info))
    return rows
