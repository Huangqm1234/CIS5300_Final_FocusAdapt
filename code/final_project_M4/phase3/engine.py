from time import perf_counter
from itertools import accumulate
import torch
from safetensors.torch import load_file
from m4.core import load_generator
from m4.generate import render
from m4.feedback import Feedback
from phase2 import decoder as kv
from phase2.evaluation import tokens
from phase25.runtime import Decoder, Run
from phase25.generation import full_batch
from phase25.validation import plan_batch,simple_batch
from phase25.nli import CachedNLI
from final_project_M3.src.common import PREDICTION_FIELDS
from final_project_M3.src.token_budget import check_completion
from .common import *


def encode(tok,name,dialog,suffix):
    text=render(tok,dialog)
    ids=tokens(tok,text)
    assert ids[-len(suffix):]==suffix
    start=None
    if name in WEIGHTS:
        if name in TRAINED:
            header=tokens(tok,SYSTEM_HEADER)
            assert ids[:len(header)]==header
            start=len(header)
        else:
            start=len(ids)-len(suffix)
        ids=ids[:start]+[tok.pad_token_id]*CFG['virtual_tokens']+ids[start:]
    return ids,start,digest(text.encode())


class HybridDecoder(Decoder):
    prefix_slot=None
    def prefill(self,ids,bases,pages,only_cache=False):
        if self.prefix_slot is None:
            return super().prefill(ids,bases,pages,only_cache)
        assert self.soft is not None and not any(bases)
        loc=self.prefix_slot
        n=self.soft.shape[0]
        offsets=[0,*accumulate(map(len,ids))]
        idx=self.tensor([off+loc+j for off in offsets[:-1] for j in range(n)])
        def inject(module,inp,out):
            out[0].index_copy_(0,idx,self.soft.repeat(len(ids),1))
            return out
        handle=self.model.get_input_embeddings().register_forward_hook(inject)
        try:
            return kv.Decoder.prefill(self,ids,bases,pages,only_cache)
        finally:
            handle.remove()


class Runtime(Run):
    def __init__(self,articles,feedback=True):
        self.articles=articles
        engine=load_generator()
        self.tok=engine.tokenizer
        self.d=HybridDecoder(engine)
        self.versions=[p._version for p in engine.model.parameters()]
        if feedback:
            self.fb=Feedback(self.tok,articles)
            self.fb.classifier=CachedNLI(self.fb.classifier)
        self.vectors={}
        self.hashes={}

    def preload(self,names):
        for name in names:
            if name in WEIGHTS and name not in self.vectors:
                self.vectors[name]=load_file(str(WEIGHTS[name]))['prompt'].to(self.d.device,self.d.model.dtype)
                self.hashes[name]=digest(WEIGHTS[name].read_bytes())
                assert self.vectors[name].shape==(32,2560)

    def hybrid(self,rows,name,prompt=None):
        self.preload([name])
        encoded=[encode(self.tok,name,condition(name,r,self.articles[r['doc_id']],prompt),self.d.suffix) for r in rows]
        ids=[x[0] for x in encoded]
        cap=rows[0]['budget_tokens']-3
        self.d.soft=self.vectors.get(name)
        self.d.prefix_slot=encoded[0][1] if name in TRAINED else None
        try:
            outs=self.d.gen(ids,cap,share=False)
        finally:
            self.d.soft=self.d.prefix_slot=None
        answers=[]
        for r,(x,start,h),g in zip(rows,encoded,outs,strict=True):
            txt=self.tok.decode(g,skip_special_tokens=True)
            raw=self.tok.decode(g,skip_special_tokens=False)
            assert '<think>' not in raw and '</think>' not in raw
            info=dict(prompt_sha256=h,input_tokens=len(x),virtual_tokens=32 if start is not None else 0,
                      insert_at=start,checkpoint=self.hashes.get(name),generated_token_ids=g,generated_tokens=len(g),
                      output_tokens=check_completion(self.tok,txt,r['budget_tokens'],[],r['request_id']),
                      generation_cap=cap,enable_thinking=False,finish_reason='eos' if g[-1] in self.d.eos else 'cap')
            answers.append(dict({k:r[k] for k in PREDICTION_FIELDS},method=name,generation_metadata=info,generated_text=txt))
        return answers

    def timed(self,rows,name,path,prompt=None):
        self.preload([name])
        torch.cuda.synchronize()
        start=perf_counter()
        if name=='Simple':
            out=simple_batch(self,rows)
        elif name=='M3':
            out=plan_batch(self,rows,path)
        elif name.startswith('Strong'):
            out=full_batch(self,rows,name)
        else:
            out=self.hybrid(rows,name,prompt)
        torch.cuda.synchronize()
        elapsed=perf_counter()-start
        return out,dict(batch_seconds=elapsed,n=len(rows),seconds_per_request=elapsed/len(rows))
