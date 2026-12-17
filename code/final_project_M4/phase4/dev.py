import torch
from safetensors.torch import load_file
from phase3.engine import Runtime
from phase25.metrics import evaluate,pack
from phase3.common import condition
from phase3.engine import encode
from .common import *
from .baseline import load as frozen_dev
from .freeze import select,slate


def execute(run,batch,name,spec,path):
    family=spec['family']
    method=spec.get('baseline',{'soft':'C0','hard':'C1','hybrid':'C2'}.get(family))
    if 'checkpoint' in spec:
        file=ROOT/spec['checkpoint']
        assert spec['sha256']==digest(file.read_bytes())
        run.vectors[method]=load_file(file)['prompt'].to(run.d.device,run.d.model.dtype)
        run.hashes[method]=spec['sha256']
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    out,t=run.timed(batch,method,path,spec.get('prompt'))
    t.update(source='local',batch_size=len(out),latency_s=t['seconds_per_request'],
             peak_bytes=torch.cuda.max_memory_allocated(),gpu=[torch.cuda.get_device_name()])
    for x,r in zip(out,batch,strict=True):
        if family!='baseline':
            x['method']=name
            msg=condition(method,r,run.articles[r['doc_id']],spec.get('prompt'))
            ids,pos,h=encode(run.tok,method,msg,run.d.suffix)
            g=x['generation_metadata']
            assert g['prompt_sha256']==h and g['input_tokens']==len(ids) and pos==g['insert_at']
            assert g.get('checkpoint')==spec.get('sha256') and g['generation_cap']==r['budget_tokens']-3
            assert not g['enable_thinking'] and 'planning_metadata' not in x
            if 'prompt' in spec:assert str(msg).count(spec['prompt'])==1
            if family=='hybrid':
                plain,_,_=encode(run.tok,'C1',msg,run.d.suffix)
                assert ids[:pos]+ids[pos+32:]==plain and pos==len(plain)-len(run.d.suffix)
    return out,t


def evaluate_item(run,batch,name,spec,path,split):
    path.mkdir(parents=True,exist_ok=True)
    pred=path/'predictions.jsonl'
    if not pred.exists():
        ok=False
        if split=='dev' and name in BASE:
            try:
                out,report,t=frozen_dev(name,batch[0]['budget_tokens'],batch,run)
                save(path/'official.json',report)
                ok=True
            except (AssertionError,ValueError,KeyError,FileNotFoundError) as error:
                import traceback
                print('Dev cache mismatch',name,repr(error))
                (path/'mismatch.log').write_text(traceback.format_exc())
        if not ok:out,t=execute(run,batch,name,spec,path)
        save(path/'cost.json',t)
        save_rows(pred,out)
    rows=aligned(score.read_jsonl(pred),batch)
    t=read(path/'cost.json')
    if t['source']=='frozen M3 Dev':
        report=read(path/'official.json')


        view={**report,'nli':report['run']['nli'],'threshold':report['run']['threshold'],'glider':False}
        item=pack(rows,view,run.tok)
        save(path/'result.json',item)
    else:
        item=evaluate(run,path,batch)
    m=item['metrics']
    keep='FEC BEC EG completeness EFAS J budget_utilization input_tokens summary_tokens planning_tokens generated_tokens total_tokens displayed_tokens length_limit truncation'.split()
    metrics={k:m[k] for k in keep}
    virtual=spec.get('virtual',0)
    metrics.update(virtual_tokens=virtual,text_tokens=m['input_tokens']-virtual,
             violation=mean(int(x['generation_metadata']['output_tokens']>x['budget_tokens']) for x in rows),
             latency_s=t['latency_s'],peak_gib=t['peak_bytes']/2**30,batch_size=t['batch_size'])
    assert metrics['violation']==0
    return metrics


def evaluate_split(split_name,a,rows,models,out,locked_ns):
    run=Runtime(a)
    run.fb.facts=score.read_jsonl(M3/'data'/split_name/'facts.jsonl')
    assert set(x['doc_id'] for x in run.fb.facts)==set(a)
    run.d.gen([[1,1]]*len(subset(rows,B[0])),3,share=False)
    done={n:dict(budgets={}) for n in models}
    for b in B:
        batch=subset(rows,b)
        seen={}
        for name,spec in models.items():
            path=out/name/str(b)
            tic=perf_counter()
            signature=(spec.get('baseline'),spec.get('sha256'),spec.get('prompt'))
            if signature in seen:

                import shutil
                origin=out/seen[signature]/str(b)
                path.mkdir(parents=True,exist_ok=True)
                for file in ['scores.json','result.json','cost.json']:
                    shutil.copyfile(origin/file,path/file)
                save_rows(path/'predictions.jsonl',[{**x,'method':name} for x in score.read_jsonl(origin/'predictions.jsonl')])
                save(path/'alias.json',dict(method=seen[signature]))
                metrics=done[seen[signature]]['budgets'][str(b)]
            else:
                metrics=evaluate_item(run,batch,name,spec,path,split_name)
                seen[signature]=name
            assert (path/'predictions.jsonl').stat().st_mtime_ns>=locked_ns
            done[name]['budgets'][str(b)]=metrics
            print(split_name,b,name,round(metrics['J'],6),'elapsed',round(perf_counter()-tic,1))
    for name,v in done.items():
        items=list(v['budgets'].values())
        v['macro']={k:mean(x[k] for x in items) for k in items[0]}
        v['macro']['peak_gib']=max(x['peak_gib'] for x in items)
    return dict(results=done,**run.frozen())


@torch.inference_mode()
def main():
    lockinfo=read(D/'freeze/complete.json')
    file=D/'freeze/slate.json'
    assert digest(file.read_bytes())==lockinfo['sha256']
    frozen=read(file)
    assert frozen['models']==slate() and frozen['rules']==C['selection']
    for file in (D/'logs').glob('*_sha256.json'):
        for k,h in read(file).items():
            assert digest((ROOT.parent/k).read_bytes())==h,k
    a,rows=group('dev')
    result=evaluate_split('dev',a,rows,frozen['models'],D/'dev',lockinfo['locked_ns'])
    selected=select(result['results'])
    lock(D/'dev/selection.json',selected)
    save(D/'dev/complete.json',dict(**result,completed_ns=time_ns()))
    print('Dev selection',selected['winners'])

if __name__=='__main__':main()
