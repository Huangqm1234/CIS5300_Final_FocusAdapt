import json
from types import SimpleNamespace
from collections import Counter
import torch
from final_project_M3.src.glider import GliderJudge,build_prompt,parse_response
from phase2 import decoder as kv
from .common import *


class Pages(kv.Decoder):
    
    def __init__(self,model):
        kv.WIDTH,kv.PAGES=32,320
        model.config.head_dim=model.config.hidden_size//model.config.num_attention_heads
        super().__init__(SimpleNamespace(model=model,device=model.device))
        assert model.config.sliding_window>=8192 and model.config.original_max_position_embeddings==4096
        self.tables={}
        emb=model.model.embed_tokens.weight
        for n in [4096,8192]:
            self.tables[n]=model.model.rotary_emb(emb,torch.arange(n,device=model.device)[None])
        self.mode=4096

    def graph(self,n,temp,blocks,lengths,first):

        if not hasattr(self,'banks'):self.banks={4096:{},8192:{}}
        self.graphs=self.banks[self.mode]
        return super().graph(n,temp,blocks,lengths,first)

    def forward(self,ids,pos,cuq,blocks,lengths,max_q,last=None):
        self.cuq,self.blocks,self.lengths,self.max_q=cuq,blocks,lengths,max_q
        self.cuk=torch.nn.functional.pad(lengths.cumsum(0,dtype=torch.int32),(1,0))
        core=self.model.model
        x=core.embed_tokens(ids[None])
        rope=tuple(t.index_select(1,pos) for t in self.tables[self.mode])
        for layer in core.layers:
            x=layer(x,position_embeddings=rope,position_ids=pos[None],attention_mask=None,use_cache=False)
        h=core.norm(x[0] if last is None else x[0].index_select(0,last))
        return self.model.lm_head(h).float()

    def prefill(self,ids,bases,pages,only_cache=False):
        if sum(map(len,ids))>12000 and len(ids)>1:
            i=len(ids)//2
            return torch.cat([self.prefill(ids[s],bases[s],pages[s]) for s in (slice(i),slice(i,None))])
        return super().prefill(ids,bases,pages,only_cache)


def snapshot():
    path=P/'models/glider'
    cfg=read_yaml(M3/'configs/scoring.yaml')['glider']
    meta=read(path/'model_metadata.json')
    assert meta['repo_id']==cfg['model_id'] and meta['revision']==cfg['revision']
    return path,cfg


class BatchJudge:
    def __init__(self,root):
        self.root=root
        self.root.mkdir(parents=True,exist_ok=True)
        path,cfg=snapshot()
        self.cfg=cfg
        self.judge=GliderJudge(str(path),cfg['revision'],'cuda',str(path),
              max_length=cfg['max_length'],max_new_tokens=cfg['max_new_tokens'],local_files_only=True,dtype='float16')
        self.judge.model.requires_grad_(False)
        self.meta=dict(self.judge.metadata,model_id=cfg['model_id'],backend='paged FP16 greedy / M3 parser',
                       gpu=torch.cuda.get_device_name())
        self.tok=self.judge.tokenizer
        self.pending={}
        self.cache={}
        self.counts=Counter()
        self.lookups={}
        self.collect=True
        self.calls=Counter()
        for p in self.root.glob('batch*.jsonl'):
            for x in score.read_jsonl(p):
                self.cache[x['prompt_sha256']]=x
        self.i=len(list(self.root.glob('batch*.jsonl')))

    def import_exact(self,report):
        for r in report['requests']:
            for x in [*r['judge']['focus_relevance'].values(),r['judge']['FF'],r['judge']['RD'],
                      *(t for row in r['semantic']['ratings'] for t in row)]:
                if 'prompt_sha256' in x and x.get('score') is not None and parse_response(x['raw_output'])['score']==x['score']:
                    self.cache.setdefault(x['prompt_sha256'],x)

    def score(self,metric,data):
        prompt=build_prompt(metric,data)
        if not self.collect:
            return self.cache[self.lookups[prompt]]
        self.calls[metric]+=1
        if prompt not in self.lookups:
            rendered=self.tok.apply_chat_template([dict(role='user',content=prompt)],tokenize=False,add_generation_prompt=True)
            h=digest(rendered.encode())
            self.lookups[prompt]=h
            if h not in self.cache:
                ids=self.tok.encode(rendered,add_special_tokens=False)
                if len(ids)+1024>8192:
                    self.cache[h]=dict(score=None,error='GLIDER context exceeded, untruncated',prompt_sha256=h)
                else:
                    self.pending[h]=(metric,ids)
            else:self.counts['hits']+=1
        return dict(score=None,error='pending')

    def save_batch(self,finished):
        if not finished:return
        save_rows(self.root/f'batch{self.i:05}.jsonl',finished)
        self.i+=1

    @torch.inference_mode()
    def process(self):
        self.collect=False
        todo=[(k,m,x,[]) for k,(m,x) in self.pending.items()]
        self.pending.clear()
        if not todo:return
        decoder=Pages(self.judge.model)
        start=perf_counter()
        total=len(todo)
        print('GLIDER calls',self.calls,'unique pending',total,'hits',self.counts)
        probe=todo[0][2]
        if len(probe)<=4096:

            with torch.no_grad():
                logits=self.judge.model(input_ids=decoder.tensor([probe]),use_cache=False,logits_to_keep=1).logits[0,-1].float()
            with decoder.active():
                pages,bases,x=decoder.layout([probe],2,False)
                ours=decoder.prefill(x,bases,pages)[0]
            delta=(logits-ours).abs()
            check=dict(reference=int(logits.argmax()),paged=int(ours.argmax()),max_diff=delta.max().item(),
                       mean_diff=delta.mean().item(),hash=todo[0][0])
            assert torch.isfinite(ours).all() and check['mean_diff']<0.3,check
            save(self.root/'probe.json',check)
        while todo:


            todo.sort(key=lambda v:(len(v[3]),len(v[2])+len(v[3])))
            h,metric,src,prefix=todo[0]
            first=len(src)+len(prefix)
            decoder.mode=4096 if first<=4096 else 8192
            group=[]
            max_len=0
            for task in todo[:80]:
                _,_,x,g=task
                n=len(x)+len(g)
                if len(g)!=len(prefix) or (n<=4096)!=(first<=4096):break
                reserve=min(1024-len(g),384,decoder.mode+1-n)
                if (len(group)+1)*((n+reserve+255)//256)>kv.PAGES:break
                group.append(task)
                max_len=n
            assert group
            count=len(group)
            if count>12 and count<len(todo):count=max(k for k in (12,16,20,24,28,32,40,48,56,64,72,80) if k<=count)
            group=group[:count]
            todo=todo[count:]
            inputs=[x+g for _,_,x,g in group]
            remain=1024-len(prefix)
            cap=min(remain,decoder.mode+1-max(map(len,inputs)),kv.PAGES//count*256-max(map(len,inputs)))
            assert cap>=1
            if cap==1:
                with decoder.active():
                    outputs=[]
                    for x in inputs:
                        pages,bases,z=decoder.layout([x],1,False)
                        outputs.append([int(decoder.prefill(z,bases,pages).argmax(-1).item())])
            else:
                outputs=decoder.generate(inputs,cap,share=False)
            finished=[]
            for (k,m,src,g),v in zip(group,outputs,strict=True):
                g=g+v
                if g[-1] not in decoder.eos and len(g)<1024:
                    todo.append((k,m,src,g))
                    continue
                ans=parse_response(self.tok.decode(g,skip_special_tokens=True))
                ans.update(prompt_sha256=k,input_tokens=len(src),output_tokens=len(g),metric=m,generated_token_ids=g)
                self.cache[k]=ans
                finished.append(ans)
            self.save_batch(finished)
            if self.i%5==0 or not todo:
                print('GLIDER',total-len(todo),'/',total,'batch',count,'cap',cap,round(perf_counter()-start,1))
        assert set(self.lookups.values())<=self.cache.keys()
