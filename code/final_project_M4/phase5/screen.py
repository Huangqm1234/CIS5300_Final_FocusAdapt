import torch
from phase3.engine import Runtime
from phase25.metrics import pack
from phase4.dev import evaluate_item
from .common import *
from .reference import load,paths


def historical(run,name,b,batch,path):
    path.mkdir(parents=True,exist_ok=True)
    pred,out,cost=load(name,b,batch,run)
    view=dict(out,glider=False,nli=out['run']['nli'],threshold=out['run']['threshold'])
    item=pack(pred,view,run.tok)
    m=item['metrics']
    save(path/'cost.json',cost)
    save_rows(path/'predictions.jsonl',pred)
    save(path/'official.json',out)
    save(path/'result.json',item)
    keep='FEC BEC EG completeness EFAS J budget_utilization input_tokens summary_tokens planning_tokens generated_tokens total_tokens displayed_tokens length_limit truncation'.split()
    return dict(**{k:m[k] for k in keep},virtual_tokens=0,text_tokens=m['input_tokens'],
             violation=mean(int(x['generation_metadata']['output_tokens']>b) for x in pred),
             latency_s=cost['latency_s'],peak_gib=cost['peak_bytes']/2**30 if cost['peak_bytes'] else None,batch_size=1)


@torch.inference_mode()
def main():
    cfg=frozen()
    a,rows=official_data()
    T.mkdir(parents=True,exist_ok=True)
    lock(T/'manifest.json',dict(articles=list(a),requests=[r['request_id'] for r in rows],
        hashes={p.name:sha(p) for p in sorted((M3/'data/test').glob('*.jsonl'))},
        config_sha256=sha(L),methods=list(cfg['methods'])))
    start=perf_counter()
    run=Runtime(a)
    run.fb.facts=score.read_jsonl(M3/'data/test/facts.jsonl')
    assert {r['doc_id'] for r in run.fb.facts}==set(a)
    run.d.gen([[1,1]]*32,3,share=False)
    raw={n:dict(budgets={}) for n in cfg['methods']}
    for b in B:
        batch=subset(rows,b)
        assert len(batch)==32
        seen={}
        for name,spec in cfg['methods'].items():
            path=T/name/str(b)
            sig=(spec.get('baseline'),spec.get('sha256'),spec.get('prompt'))
            if name in BASE and not (path/'rerun.json').exists():
                v=historical(run,name,b,batch,path)
            elif sig in seen:
                source=T/seen[sig]/str(b)
                path.mkdir(parents=True,exist_ok=True)
                for f in ['result.json','scores.json','cost.json']:
                    shutil.copyfile(source/f,path/f)
                save_rows(path/'predictions.jsonl',[{**x,'method':name} for x in score.read_jsonl(source/'predictions.jsonl')])
                save(path/'alias.json',dict(method=seen[sig]))
                v=raw[seen[sig]]['budgets'][str(b)]
            else:
                v=evaluate_item(run,batch,name,spec,path,'test')
            aligned(score.read_jsonl(path/'predictions.jsonl'),batch)
            assert (path/'predictions.jsonl').stat().st_mtime_ns>=cfg['frozen_ns']
            raw[name]['budgets'][str(b)]=v
            seen[sig]=name
            print('Test',b,name,round(v['J'],5),read(path/'cost.json')['source'],round(perf_counter()-start,1))
    for name,v in raw.items():
        items=list(v['budgets'].values())
        v['macro']={k:mean(x[k] for x in items) if all(x[k]!=None for x in items) else None for k in items[0]}
        if v['macro']['peak_gib'] is not None:v['macro']['peak_gib']=max(x['peak_gib'] for x in items)
    save(T/'complete.json',dict(results=raw,seconds=perf_counter()-start,completed_utc=now(),**run.frozen()))

if __name__=='__main__':main()
