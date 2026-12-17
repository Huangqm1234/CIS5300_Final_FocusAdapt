from os.path import commonprefix
from time import perf_counter
from statistics import mean
from math import isfinite
import torch
from torch.nn import functional as F
from torch.nn.attention.varlen import varlen_attn
from torch.utils.checkpoint import checkpoint
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
from safetensors.torch import load_file,save_file
from m4.core import load_generator
from m4.soft import SoftPrompt
from .engine import encode,tokens
from .common import *


def example(tok,a,name,pair,weight,shared=True):


    seq=[]; ys=[]; starts=[]; prefix=[]
    suffix=tokens(tok,"<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n")
    for r in pair:
        ids,pos,_=encode(tok,name,condition(name,r,a[r['doc_id']]),suffix)
        y=tokens(tok,r['generated_text'])
        assert len(y)>0 and pos==len(tokens(tok,SYSTEM_HEADER))
        starts.append(pos)
        prefix.append(ids)
        seq.append(ids+y[:-1])
        ys.append(y)
    split=len(commonprefix(prefix)) if shared else 0
    n0,n1=map(len,seq)
    locs=[starts[0]] if shared else [starts[0],n0+starts[1]]
    kv=list(range(n0))+list(range(split))+list(range(n0,n0+n1-split))
    take=list(range(n0-len(ys[0]),n0))+list(range(n0+n1-split-len(ys[1]),n0+n1-split))

    assert len(take)==len(ys[0])+len(ys[1])
    x=seq[0]+seq[1][split:]
    assert [x[i] for i in kv]==seq[0]+seq[1]
    assert all(x[loc:loc+32]==[tok.pad_token_id]*32 for loc in locs)
    positions=list(range(n0))+list(range(split,n1))
    return dict(pid=pair[0]['pair_id'],request_ids=[r['request_id'] for r in pair],weight=weight,slot=locs,
                prefix=split,max_len=max(n0,n1),nlabels=list(map(len,ys)),input_count=sum(map(len,prefix)),
                ids=x,which=kv,positions=positions,cuq=[0,n0,len(x)],cuk=[0,n0,n0+n1],
                take=take,labels=ys[0]+ys[1])


class PairedPrefix(SoftPrompt):
    def __init__(self,engine):
        super().__init__(engine,{**P1,**CFG})
        assert torch.equal(self.prompt.cpu().detach(),load_file(str(SOFT['E0']))['prompt'])
        self.recompute=False
        ALL_ATTENTION_FUNCTIONS.register('m4_paired',self.attend)
        self.model.config._attn_implementation='m4_paired'

    def attend(self,module,query,key,value,mask,scaling,**kwargs):
        b=self.batch
        def ordered(x):
            return x[0].transpose(0,1).index_select(0,b['which'])
        z=varlen_attn(query[0].transpose(0,1),ordered(key),ordered(value),b['cuq'],b['cuk'],
                      b['max_len'],b['max_len'],scale=scaling,window_size=(-1,0),enable_gqa=True)
        return z.unsqueeze(0),None

    def prepare(self,row):
        return {k:torch.tensor(v,device=self.device,dtype=torch.int32 if k in ('cuq','cuk') else torch.long)
               if k in ('ids','which','positions','cuq','cuk','take','labels') else v for k,v in row.items()}

    def loss(self,b):
        self.batch=b
        h=self.embed(b['ids'])
        for i in b['slot']:
            h[i:i+32]=self.prompt.to(h.dtype)
        h=h[None]
        core=self.model.model
        pos=b['positions'][None]
        rope=core.rotary_emb(h,pos)
        for i,layer in enumerate(core.layers):
            def block(x,layer=layer):
                return layer(x,position_embeddings=rope,attention_mask=None,position_ids=pos,use_cache=False)
            if self.recompute and torch.is_grad_enabled():
                h=checkpoint(block,h,use_reentrant=False,preserve_rng_state=False)
            else:
                h=block(h)
        h=core.norm(h[0].index_select(0,b['take']))
        loss=F.cross_entropy(self.model.lm_head(h).float(),b['labels'],reduction='none')
        ce=torch.stack([x.mean() for x in loss.split(b['nlabels'])])
        return ce,ce.mean()*b['weight']

    def grad(self,b):
        self.optimizer.zero_grad(set_to_none=True)
        ce,total=self.loss(b)
        total.backward()
        norm=torch.nn.utils.clip_grad_norm_([self.prompt],CFG['clip'],error_if_nonfinite=True)
        return ce.detach(),total.detach(),norm.detach()

    def update(self,b):
        ce,total,norm=self.grad(b)
        self.optimizer.step()
        self.check_frozen()
        return torch.cat([ce,total[None],norm[None],(self.prompt.detach()-self.initial).norm()[None]]).tolist()

    @torch.no_grad()
    def monitor(self,group):
        return mean(v for b in group for v in self.loss(b)[0].tolist())


def batches(engine,a,targets,weights,name):
    out=[]
    for r,s in zip(targets[::2],targets[1::2],strict=True):
        assert r['pair_id']==s['pair_id'] and r['focus_topic_id']!=s['focus_topic_id']
        out.append(example(engine.tokenizer,a,name,[r,s],weights[r['pair_id']]))
    return out


def save_state(folder,obj,epoch,steps):
    path=folder/f'epoch_{epoch}.safetensors'
    tmp=path.with_suffix('.part')
    save_file({'prompt':obj.prompt.detach().cpu()},str(tmp),metadata={'placement':'after system header'})
    tmp.replace(path)

    tmp=folder/'adam.part'
    torch.save(obj.optimizer.state_dict(),tmp)
    tmp.replace(folder/f'adam_{epoch}.pt')
    save_rows(folder/'steps.jsonl',steps)


def fit(name,engine,a,targets,weights):
    root=D/'training'/name
    root.mkdir(parents=True,exist_ok=True)
    if (root/'result.json').exists():
        return read(root/'result.json')
    start=perf_counter()
    torch.manual_seed(CFG['training_seed'])
    obj=PairedPrefix(engine)
    cpu=batches(engine,a,targets,weights,name)
    group=[obj.prepare(x) for x in cpu]

    monitor=group[::CFG['train_articles']]
    assert len(monitor)==4 and len(group)==64
    if (root/'epochs.jsonl').exists():
        hist=score.read_jsonl(root/'epochs.jsonl')
        epoch=hist[-1]['epoch']
        obj.load(root/f'epoch_{epoch}.safetensors')
        obj.optimizer.load_state_dict(torch.load(root/f'adam_{epoch}.pt',map_location='cpu',weights_only=True))
        steps=score.read_jsonl(root/'steps.jsonl')[:epoch*len(group)]
        assert len(steps)==epoch*len(group)
        obj.recompute=hist[-1]['recompute']
    else:

        ix=min(range(len(cpu)),key=lambda i:len(cpu[i]['ids']))
        pair=targets[2*ix:2*ix+2]
        unshared=obj.prepare(example(engine.tokenizer,a,name,pair,weights[pair[0]['pair_id']],False))
        with torch.no_grad():
            ref=obj.loss(unshared)[0]
            packed=obj.loss(group[ix])[0]
        diff=(packed-ref).abs().max().item()
        print('branch check',name,ref.tolist(),packed.tolist(),diff,flush=True)
        assert diff<.05
        import gc
        try:
            obj.grad(max(group,key=lambda b:len(b['ids'])))
        except torch.cuda.OutOfMemoryError:
            obj.recompute=True
            print(name,'retry with activation checkpointing',flush=True)
        if obj.recompute:
            obj.optimizer.zero_grad(set_to_none=True)
            gc.collect()
            torch.cuda.empty_cache()
            obj.grad(max(group,key=lambda b:len(b['ids'])))
        obj.optimizer.zero_grad(set_to_none=True)
        obj.check_frozen()
        steps=[]
        save_state(root,obj,0,steps)
        hist=[dict(epoch=0,monitor_ce=obj.monitor(monitor),recompute=obj.recompute,branch_error=diff)]
        save_rows(root/'epochs.jsonl',hist)
        print(name,hist[0],flush=True)
    rng=Random(CFG['training_seed'])
    for epoch in range(1,CFG['epochs']+1):
        order=list(group)
        rng.shuffle(order)
        if epoch<len(hist):
            continue
        tic=perf_counter()
        for i,b in enumerate(order):
            t=perf_counter()
            c1,c2,loss,norm,delta=obj.update(b)
            assert norm>0 and delta>0 and all(map(isfinite,(c1,c2,loss,norm,delta)))
            steps.append(dict(epoch=epoch,step=len(steps)+1,pair_id=b['pid'],requests=b['request_ids'],
                         pair_weight=b['weight'],target_tokens=b['nlabels'],logical_input_tokens=b['input_count'],
                         shared_tokens=b['prefix'],processed_positions=len(b['ids']),ce=[c1,c2],
                         weighted_ce=loss,grad_norm=norm,prompt_delta_l2=delta,seconds=perf_counter()-t))
            if i==0 or (i+1)%8==0:
                save_rows(root/'steps.jsonl',steps)
                print(name,'epoch',epoch,'step',i+1,'ce',round(loss,4),'elapsed',round(perf_counter()-tic,2),flush=True)
        save_state(root,obj,epoch,steps)
        recent=steps[-len(group):]
        hist.append(dict(epoch=epoch,monitor_ce=obj.monitor(monitor),recompute=obj.recompute,
                 mean_online_ce=mean(v for row in recent for v in row['ce']),
                 mean_weighted_ce=mean(row['weighted_ce'] for row in recent),seconds=perf_counter()-tic))
        save_rows(root/'epochs.jsonl',hist)
        print(name,hist[-1],flush=True)
    obj.load(WEIGHTS[name])
    assert abs(obj.monitor(monitor)-hist[-1]['monitor_ce'])<.001
    result=dict(name=name,steps=len(steps),training_seconds=perf_counter()-start,
           train_ce_initial=hist[0]['monitor_ce'],train_ce_end=hist[-1]['monitor_ce'],
           gradient_range=[min(r['grad_norm'] for r in steps),max(r['grad_norm'] for r in steps)],
           peak_bytes=torch.cuda.max_memory_allocated(),base_trainable=sum(p.requires_grad for p in obj.model.parameters()),
           base_grads=sum(p.grad is not None for p in obj.model.parameters()),**obj.audit(),
           checkpoint=digest(WEIGHTS[name].read_bytes()))
    save(root/'result.json',result)
    return result


def main():
    a,tr,_=dataset()
    pin('training',['phase3/train.py','m4/soft.py','phase3/common.py','phase3/engine.py',
                    str((D/'targets.jsonl').relative_to(ROOT)),str((D/'selection.json').relative_to(ROOT))])
    targets=aligned(score.read_jsonl(D/'targets.jsonl'),tr)
    weights=read(D/'selection.json')['weights']
    engine=load_generator()
    out={}
    for name in TRAINED:
        out[name]=fit(name,engine,a,targets,weights)
        import gc
        gc.collect()
        torch.cuda.empty_cache()
    save(D/'training/complete.json',out)


if __name__=='__main__':
    main()
