import torch


class CachedNLI:
    def __init__(self, base):
        self.base = base
        self.metadata = base.metadata
        self.graphs = {}
        self.cache = {}
        self.pair_count = 0
        self.requested = 0
        base.model.requires_grad_(False)

    def capture(self, shape):
        base = self.base
        model = base.model
        enc = model.deberta.encoder
        device = base.device
        x = torch.ones(shape, dtype=torch.long, device=device)
        mask = torch.ones_like(x)
        def run():
            return model(input_ids=x, attention_mask=mask).logits.softmax(-1)

        old = enc.get_rel_pos
        rel = old(torch.zeros((1, shape[1], 1), device=device))
        enc.get_rel_pos = lambda *args, **kwargs: rel
        try:
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for _ in range(2):
                    run()
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g, stream=stream):
                    y = run()
            torch.cuda.current_stream().wait_stream(stream)
        finally:
            enc.get_rel_pos = old
        self.graphs[shape] = (g,x,mask,y,rel)

    @torch.inference_mode()
    def fill(self, pairs):
        missing = list(dict.fromkeys(p for p in pairs if p not in self.cache))
        if not missing:
            return
        base = self.base
        enc = base.tokenizer([p[0] for p in missing],[p[1] for p in missing],
                             truncation=False,padding=False,return_token_type_ids=False)
        groups = {}
        for pair,ids in zip(missing,enc['input_ids'],strict=True):
            if len(ids)>base.max_length:
                raise ValueError("NLI input too long")
            size = next(n for n in (64,96,144,224,320,512) if len(ids)<=n)
            groups.setdefault(size,[]).append((pair,ids))
        for w,rows in groups.items():
            if w>144:
                keys = [p for p,_ in rows]
                self.cache.update(zip(keys,base.predict(keys),strict=True))
                continue
            n = base.batch_size
            shape = (n,w)
            if shape not in self.graphs:
                self.capture(shape)
            graph,x,mask,y,_ = self.graphs[shape]
            pad = base.tokenizer.pad_token_id
            ids = [r+[pad]*(w-len(r)) for _,r in rows]
            ids.extend([ids[-1]]*((-len(ids))%n))
            inp = torch.tensor(ids,dtype=torch.long,device=base.device)
            masks = inp.ne(pad).long()
            output = []
            for i in range(0,len(ids),n):
                x.copy_(inp[i:i+n])
                mask.copy_(masks[i:i+n])
                graph.replay()
                output.append(y.clone())
            prob = torch.cat(output)[:len(rows)].cpu().tolist()
            for (pair,_),p in zip(rows,prob,strict=True):
                self.cache[pair] = p[base.labels['entailment']],p[base.labels['contradiction']]
        self.pair_count += len(missing)

    def predict(self, pairs):
        pairs = list(pairs)
        self.requested += len(pairs)
        self.fill(pairs)
        return (self.cache[p] for p in pairs)
