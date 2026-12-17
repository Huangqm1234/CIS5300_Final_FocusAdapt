from itertools import accumulate
from os.path import commonprefix
import torch
from phase2 import decoder as kv
from phase2.prompts import messages
from phase2.evaluation import tokens, generate
from m4.core import load_generator
from m4.feedback import Feedback
from m4.generate import render
from .common import *
from .nli import CachedNLI


class Decoder(kv.Decoder):
    def __init__(self,engine):

        kv.WIDTH, kv.PAGES = 32, 640
        super().__init__(engine)
        self.soft = None
        self.suffix = tokens(engine.tokenizer,"<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n")

    def prefill(self, ids, bases, pages, only_cache=False):
        if self.soft is None:
            return super().prefill(ids,bases,pages,only_cache)

        n = self.soft.size(0)
        assert all(s[-len(self.suffix):] == self.suffix for s in ids)
        ends = [v-len(self.suffix) for v in accumulate(map(len,ids))]
        positions = self.tensor([i for end in ends for i in range(end-n,end)])
        def insert(module, args, out):
            out[0].index_copy_(0,positions,self.soft.repeat(len(ids),1))
            return out
        hook = self.model.get_input_embeddings().register_forward_hook(insert)
        try:
            return super().prefill(ids,bases,pages,only_cache)
        finally:
            hook.remove()

    def sample(self,logits,temp):
        if temp != 'plan':
            return super().sample(logits,temp)

        scores,ids = torch.topk(logits/.6,20,dim=1)
        p = scores.softmax(-1)
        p = p.masked_fill(p.cumsum(-1)-p >= .95,0.)
        ix = (p/torch.empty_like(p).exponential_()).argmax(-1,keepdim=True)
        return ids.gather(1,ix).squeeze(-1)

    def gen(self,ids,cap,**kw):
        
        try:
            self.layout(ids,cap,kw.get('share',True))
        except ValueError:
            if len(ids)<2:
                raise
            mid=len(ids)//2
            return self.gen(ids[:mid],cap,**kw)+self.gen(ids[mid:],cap,**kw)
        return super().generate(ids,cap,**kw)


class Run:
    def __init__(self,articles):
        self.articles = articles
        engine = load_generator()
        self.tok = engine.tokenizer
        self.d = Decoder(engine)
        self.versions = [p._version for p in engine.model.parameters()]
        self.fb = Feedback(self.tok,articles)
        self.fb.classifier = CachedNLI(self.fb.classifier)

    def frozen(self):
        params = list(self.d.model.parameters())
        assert all(p.grad is None and not p.requires_grad for p in params)
        assert self.versions == [p._version for p in params]
        return dict(frozen=sum(p.numel() for p in params),trainable=0,peak_bytes=torch.cuda.max_memory_allocated(),
                    gpu=torch.cuda.get_device_name(),torch=torch.__version__)

    def prefix(self,rows):
        groups = {}
        for r in rows:
            msg = messages(self.articles[r['doc_id']],r,'')
            head = render(self.tok,msg).rsplit("Writing strategy:\n",1)[0]
            groups.setdefault(r['doc_id'],[]).append(tokens(self.tok,head)[:-2])
        self.d.cache_prefixes([commonprefix(g) for g in groups.values()])

    def hard(self,rows,prompts):
        b = rows[0]['budget_tokens']
        assert all(r['budget_tokens']==b for r in rows)
        try:
            return generate(self.d,self.articles,rows,prompts)
        except ValueError as exc:
            if 'Page capacity' not in str(exc) or len(prompts)==1:
                raise
            h=len(prompts)//2
            return self.hard(rows,prompts[:h])+self.hard(rows,prompts[h:])
