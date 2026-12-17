from dataclasses import replace
from os.path import commonprefix
import gc
import torch
from torch.nn.utils.rnn import pad_sequence
from transformers import DynamicCache
from final_project_M3.src import strong_v2
from m4.generate import render
from m4.core import load_generator
from m4.soft import Batch,positions
from phase15.students import new_strategy
from .common import *


class Cache:
    
    @torch.no_grad()
    def __init__(self,obj,a,labels,weights):
        self.entries={}
        self.shared={}
        groups={}
        for r in labels:
            dialog=strong_v2.build_messages(r,a[r['doc_id']])
            text=render(obj.tok,dialog)
            ids=obj.tok.encode(text,add_special_tokens=False)
            assert ids[-len(obj.suffix):]==obj.suffix.tolist()
            groups.setdefault(r['doc_id'],[]).append((r,ids[:-len(obj.suffix)]))
        for doc,rows in groups.items():
            assert len(rows)==8
            prefix=commonprefix([x for r,x in rows])
            assert len(prefix)>0 and all(len(x)>len(prefix) for r,x in rows)
            common=torch.tensor([prefix],device=obj.device)
            base=obj.model.model(input_ids=common,use_cache=True).past_key_values

            head=[(k.contiguous(),v.contiguous()) for k,v,_ in base]
            self.shared[doc]=head
            del base
            n=len(prefix)
            for i in range(0,len(rows),2):
                pair=rows[i:i+2]
                pid=pair[0][0]['pair_id']
                assert pair[1][0]['pair_id']==pid
                ids=[r['request_id'] for r,x in pair]
                tails=[torch.tensor(x[n:],device=obj.device) for _,x in pair]
                tail=pad_sequence(tails,batch_first=True,padding_value=obj.tok.pad_token_id,padding_side='left')
                mask=torch.nn.functional.pad(tail.ne(obj.tok.pad_token_id).long(),(n,0),value=1)
                cache=DynamicCache([(k.expand(2,-1,-1,-1),v.expand(2,-1,-1,-1)) for k,v in head])
                z=obj.model.model(input_ids=tail,attention_mask=mask,position_ids=positions(mask)[:,n:],
                                  past_key_values=cache,use_cache=True).past_key_values
                kv=[(k[:,:,n:].contiguous(),v[:,:,n:].contiguous()) for k,v,_ in z]
                del cache,z
                y=pad_sequence([obj.ids(r['generated_text']) for r,x in pair],batch_first=True,padding_value=-100)
                obj.pair_weights[tuple(ids)]=weights[pid]
                self.entries[pid]=(doc,Batch(kv,mask,y,torch.ones(2,device=obj.device),ids))
            if len(self.shared)%8==0:
                print('cached documents',len(self.shared),round(torch.cuda.memory_allocated()/2**30,2),'GiB')
        assert len(self.entries)==len(weights)

    def get(self,pid):
        doc,b=self.entries[pid]
        kv=[tuple(torch.cat((x.expand(2,-1,-1,-1),y),dim=2) for x,y in zip(h,t,strict=True))
               for h,t in zip(self.shared[doc],b.keys_values,strict=True)]
        return replace(b,keys_values=kv)


@torch.no_grad()
def check(obj,a,targets,cache):

    probe=targets[:2]
    ref=obj.prepare_batches(a,probe,{r['request_id']:1 for r in probe})[0]
    x=obj.losses(ref)[0]
    y=obj.losses(cache.get(probe[0]['pair_id']))[0]
    err=(x-y).abs().max().item()
    print('CE check',x.tolist(),y.tolist(),err)
    assert err<0.05
    return err


@torch.no_grad()
def monitor(obj,cache,ids):
    return mean(x for pid in ids for x in obj.losses(cache.get(pid))[0].tolist())


def checkpoint(folder,obj,i,steps,history):
    tmp=folder/'prompt.part'
    obj.save(tmp)
    tmp.replace(folder/f'epoch_{i}.safetensors')
    tmp=folder/'adam.part'
    torch.save(obj.optimizer.state_dict(),tmp)
    tmp.replace(folder/f'adam_{i}.pt')
    save_rows(folder/'steps.jsonl',steps)
    save_rows(folder/'epochs.jsonl',history)


def fit(engine,n):
    root=D/'soft'/str(n)
    if (root/'done.json').exists():return read(root/'done.json')
    torch.cuda.reset_peak_memory_stats()
    tic=perf_counter()
    a,tr=group(n)
    targets=aligned(score.read_jsonl(root/'targets.jsonl'),tr)
    weights=read(root/'selection.json')['weights']
    torch.manual_seed(P1['training_seed'])
    obj=new_strategy(engine)
    cache=Cache(obj,a,targets,weights)
    error=check(obj,a,targets,cache)
    pids=[r['pair_id'] for r in tr[::2]]

    probe=[pid for i,pid in enumerate(pids) if i%n<8]
    assert len(probe)==32
    rng=random.Random(P1['training_seed'])
    steps=[]
    if (root/'epochs.jsonl').exists():
        history=score.read_jsonl(root/'epochs.jsonl')
        i=len(history)-1
        obj.load(root/f'epoch_{i}.safetensors')
        obj.optimizer.load_state_dict(torch.load(root/f'adam_{i}.pt',map_location='cpu',weights_only=True))
        steps=score.read_jsonl(root/'steps.jsonl')[:i*len(pids)]
        assert len(steps)==i*len(pids)
    else:
        history=[dict(epoch=0,probe_ce=monitor(obj,cache,probe),seconds=perf_counter()-tic)]
        checkpoint(root,obj,0,[],history)
    print('soft',n,history[-1])
    for epoch in range(1,6):
        order=pids.copy()
        rng.shuffle(order)
        if epoch<len(history):continue
        start=perf_counter()
        for j,pid in enumerate(order,1):
            tick=perf_counter()
            batch=cache.get(pid)
            s=obj.step(batch)
            assert abs(s['weighted_ce']-mean(s['ce'])*weights[pid])<1e-5
            s.update(epoch=epoch,step=len(steps)+1,pair_id=pid,pair_weight=weights[pid],
                     target_tokens=int((batch.labels!=-100).sum()),input_tokens=int(batch.prefix_mask.sum())+2*(32+len(obj.suffix)),
                     seconds=perf_counter()-tick)
            steps.append(s)
            del batch
            if j%32==0:
                save_rows(root/'steps.jsonl',steps)
                print('soft',n,epoch,j,'seconds',round(perf_counter()-start,1),'CE',round(s['weighted_ce'],5))
        part=steps[-len(pids):]
        history.append(dict(epoch=epoch,probe_ce=monitor(obj,cache,probe),
                            train_ce=mean(v for x in part for v in x['ce']),weighted_ce=mean(x['weighted_ce'] for x in part),
                            grad_mean=mean(x['grad_norm'] for x in part),grad_max=max(x['grad_norm'] for x in part),
                            seconds=perf_counter()-start))
        checkpoint(root,obj,epoch,steps,history)
        print('soft',n,history[-1])
    obj.load(WEIGHTS[str(n)])
    assert abs(monitor(obj,cache,probe)-history[-1]['probe_ce'])<1e-4
    result=dict(size=n,steps=len(steps),seconds=sum(x['seconds'] for x in history),probe=probe,
           check_error=error,peak_bytes=torch.cuda.max_memory_allocated(),base_trainable=sum(p.numel() for p in obj.model.parameters() if p.requires_grad),
           base_grads=sum(p.grad is not None for p in obj.model.parameters()),**obj.audit(),
           checkpoint=digest(WEIGHTS[str(n)].read_bytes()))
    save(root/'done.json',result)
    return result


def main():
    assert all(P1[k]==v for k,v in C['soft'].items() if k in P1)
    pin('soft',[P/'soft.py',ROOT/'m4/soft.py',ROOT/'phase15/students.py',*(D/'soft'/str(n)/f for n in SIZES for f in ['selection.json','targets.jsonl'])])
    engine=load_generator()
    results={}
    for n in SIZES:
        results[str(n)]=fit(engine,n)
        gc.collect()
        torch.cuda.empty_cache()
    save(D/'soft/complete.json',results)

if __name__=='__main__':main()
