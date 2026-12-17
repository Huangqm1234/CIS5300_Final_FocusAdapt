import time
import torch
from phase4.common import ROOT, M3, data, score, ordered, B, save_rows, save, read, lock, digest
from phase25.runtime import Run
from phase25.metrics import evaluate
from phase6.compose import compose

P=ROOT/'phase7'
O=P/'runs'
F=ROOT/'phase6'

@torch.inference_mode()
def main():
    cfg=read(F/'confirm.json')
    assert cfg['methods']==['aligned']
    for file,h in cfg['files'].items():
        assert digest((F/file).read_bytes())==h,file
    seen=set(sum(read(F/'split.json')['groups'].values(),[]))
    jobs={}
    for split,n in [('dev',8),('test',16)]:
        a,r=data.load_inputs(M3/'data',split)
        assert len(a)==n and seen.isdisjoint(a)
        seen.update(a)
        jobs[split]=(a,ordered(data.derive_requests(r),list(a)))
    lock(P/'protocol.json',dict(method='aligned',control='lead',budgets=B,selection='none',
        frozen=cfg,doc_ids={s:list(v[0]) for s,v in jobs.items()},
        sha256={str(f.relative_to(ROOT.parent)):digest(f.read_bytes()) for f in
        [P/'run.py',F/'confirm.json',M3/'src/score.py',ROOT/'phase15/selection.py',
         *[p for s in jobs for p in sorted((M3/'data'/s).glob('*.jsonl'))]]}))
    print('protocol locked',torch.cuda.get_device_name())
    run=Run(jobs['dev'][0])
    for split,(articles,rows) in jobs.items():
        run.fb.articles=run.articles=articles
        run.fb.facts=score.read_jsonl(M3/'data'/split/'facts.jsonl')
        assert {r['doc_id'] for r in run.fb.facts}==set(articles)
        run.fb.classifier.cache.clear()
        for b in B:
            batch=[r for r in rows if r['budget_tokens']==b]
            assert len(batch)==2*len(articles)
            for name in ('aligned','lead'):
                path=O/split/name/str(b)/'0'
                path.mkdir(exist_ok=True,parents=True)
                if (path/'done.json').exists():continue
                start=time.perf_counter()
                if not (path/'predictions.jsonl').exists():
                    preds=compose(run,batch,name,path)
                    save_rows(path/'predictions.jsonl',preds)
                gen=time.perf_counter()-start
                m=evaluate(run,path,batch)['metrics']
                save(path/'done.json',dict(**run.frozen(),generate_s=gen,total_s=time.perf_counter()-start))
                print(split,b,name,len(batch),{k:round(m[k],5) for k in ['J','FEC','BEC','EG','completeness','generated_tokens']},round(time.perf_counter()-start,1))
    print('complete',run.frozen())

if __name__=='__main__':main()
