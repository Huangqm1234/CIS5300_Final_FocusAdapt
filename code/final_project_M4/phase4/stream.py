import torch
from . import judge as official
from .glider_batch import BatchJudge,Pages,parse_response,kv
from .common import *


class Continuous(BatchJudge):
    @torch.inference_mode()
    def process(self):
        self.collect=False
        if not self.pending:return
        d=Pages(self.judge.model)
        start=perf_counter()
        total=len(self.pending)
        print('continuous GLIDER',total,'calls',self.calls,'hits',self.counts)
        self.meta['queue']='continuous, 32 steps between admissions'
        probe=next(x for m,x in self.pending.values() if len(x)<=4096) if any(len(x)<=4096 for m,x in self.pending.values()) else None
        if probe:
            ref=d.model(input_ids=d.tensor([probe]),use_cache=False,logits_to_keep=1).logits[0,-1].float()
            with d.active():
                pages,bases,x=d.layout([probe],1,False)
                pred=d.prefill(x,bases,pages)[0]
            gap=(pred-ref).abs()
            check=dict(reference=int(ref.argmax()),paged=int(pred.argmax()),max_diff=float(gap.max()),
                        mean_diff=float(gap.mean()),hash=next(k for k,(m,x) in self.pending.items() if x==probe))
            assert torch.isfinite(pred).all() and check['mean_diff']<.3,check
            save(self.root/f'probe_stream_{self.i}.json',check)


        q=32
        d.tables[4096]=tuple(torch.cat([t,t[:,:q]],dim=1) for t in d.tables[4096])
        queues={4096:[],8192:[]}
        for k,(m,x) in self.pending.items():
            queues[4096 if len(x)<=4096 else 8192].append(dict(h=k,m=m,x=x,y=[]))
        self.pending.clear()
        completed=0
        for mode in [4096,8192]:
            d.mode=mode
            todo=queues[mode]
            todo.sort(key=lambda v:len(v['x'])+len(v['y']),reverse=True)
            pool=list(range(kv.PAGES))
            live=[]
            while live or todo:
                new=[]
                while todo and len(live)+len(new)<56:
                    t=todo[-1]
                    limit=min(len(t['x'])+1024,mode+1)
                    pages=(min(limit+q,8192)+255)//256
                    if pages>len(pool):break
                    t['pages']=pool[-pages:]
                    del pool[-pages:]
                    new.append(todo.pop())
                with d.active():
                    for i in range(0,len(new),8):
                        batch=new[i:i+8]
                        logits=d.prefill([r['x']+r['y'] for r in batch],[0]*len(batch),[r['pages'] for r in batch])
                        for t,v in zip(batch,logits.argmax(-1).tolist(),strict=True):t['y'].append(v)
                    live+=new
                    assert live and len(pool)+sum(len(t['pages']) for t in live)==kv.PAGES
                    blocks=d.tensor([t['pages']+[0]*(kv.WIDTH-len(t['pages'])) for t in live],torch.int32)
                    lengths=d.tensor([len(t['x'])+len(t['y'])-1 for t in live])
                    graph,token=d.graph(len(live),0.,blocks,lengths,d.tensor([t['y'][-1] for t in live]))
                    buf=torch.empty((q,len(live)),dtype=torch.long,device=d.device)
                    steps=min(q,max(1024-len(t['y']) for t in live))
                    for i in range(steps):
                        graph.replay()
                        buf[i].copy_(token)
                    results=buf[:steps].T.tolist()
                finished=[]
                keep=[]
                for t,v in zip(live,results,strict=True):
                    g=t['y']
                    cap=min(1024,mode+1-len(t['x']))
                    if g[-1] not in d.eos:
                        for token_id in v:
                            if len(g)>=cap:break
                            g.append(token_id)
                            if token_id in d.eos:break
                    if g[-1] in d.eos or len(g)==1024:
                        assert len(g)<=cap and not set(g[:-1]).intersection(d.eos)
                        ans=parse_response(self.tok.decode(g,skip_special_tokens=True))
                        ans.update(prompt_sha256=t['h'],input_tokens=len(t['x']),output_tokens=len(g),metric=t['m'],generated_token_ids=g)
                        self.cache[t['h']]=ans
                        finished.append(ans)
                    elif len(g)==cap:
                        assert mode==4096 and len(t['x'])+len(g)==4097
                        queues[8192].append(t)
                    else:
                        keep.append(t)
                        continue
                    pool.extend(t.pop('pages'))
                live=keep
                self.save_batch(finished)
                completed+=len(finished)
                if (finished and self.i%10==0) or not live:
                    print('GLIDER',completed,'/',total,'mode',mode,'active',len(live),'queued',len(todo),
                          'seconds',round(perf_counter()-start,1),'GiB',round(torch.cuda.max_memory_allocated()/2**30,2))
            assert sorted(pool)==list(range(kv.PAGES))
        assert total==completed and set(self.lookups.values())<=self.cache.keys()


def register():
    pin('schedule',[P/'stream.py',ROOT/'phase2/decoder.py'])
    official.BatchJudge=Continuous

if __name__=='__main__':
    register()
    official.main()
