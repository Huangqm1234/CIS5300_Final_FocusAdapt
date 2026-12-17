from contextlib import contextmanager
from itertools import accumulate, chain
import torch
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

PAGE = 256
WIDTH = 16
PAGES = 480


class Decoder:
    def __init__(self, engine):
        self.engine = engine
        self.model = engine.model
        cfg = self.model.config
        self.device = engine.device
        self.eos = self.model.generation_config.eos_token_id
        self.memory = torch.empty((cfg.num_hidden_layers, 2, PAGES, PAGE, cfg.num_key_value_heads,
                                   cfg.head_dim), dtype=self.model.dtype, device=self.device)
        self.shared = {}
        self.free = 0
        self.graphs = {}
        ALL_ATTENTION_FUNCTIONS.register("focusadapt_phase2", self.attention)

    @contextmanager
    def active(self):
        cfg = self.model.config
        original = cfg._attn_implementation
        cfg._attn_implementation = "focusadapt_phase2"
        try:
            yield
        finally:
            cfg._attn_implementation = original

    def tensor(self, values, dtype=torch.long):
        return torch.tensor(values, device=self.device, dtype=dtype)

    def attention(self, module, query, key, value, mask, scaling, **kw):
        keys, values = self.memory[module.layer_idx].unbind(0)
        for dest, src in ((keys, key), (values, value)):
            dest.flatten(0, 1).index_copy_(0, self.slots, src[0].transpose(0, 1))
        x = torch.ops.aten._flash_attention_forward(
            query[0].transpose(0, 1), keys, values, self.cuq, self.cuk, self.max_q, WIDTH*PAGE,
            0.0, True, False, scale=scaling, seqused_k=self.lengths, block_table=self.blocks)[0]
        return x.unsqueeze(0), None

    def forward(self, ids, pos, cuq, blocks, lengths, max_q, last=None):
        self.cuq, self.blocks, self.lengths, self.max_q = cuq, blocks, lengths, max_q
        self.cuk = torch.nn.functional.pad(lengths.cumsum(0, dtype=torch.int32), (1, 0))
        h = self.model.model(input_ids=ids[None], position_ids=pos[None],
                             attention_mask={"full_attention": None}, use_cache=False).last_hidden_state[0]
        if last is False:
            return
        return self.model.lm_head(h if last is None else h.index_select(0, last)).float()

    def prefill(self, ids, bases, pages, only_cache=False):
        sizes = list(map(len, ids))
        pos = [list(range(p, p+n)) for p, n in zip(bases, sizes, strict=True)]
        self.slots = self.tensor([b[x // PAGE]*PAGE + x % PAGE for b, row in zip(pages, pos) for x in row])
        cu = [0, *accumulate(sizes)]
        return self.forward(self.tensor(list(chain.from_iterable(ids))),
                            self.tensor(list(chain.from_iterable(pos))), self.tensor(cu, torch.int32),
                            self.tensor([p + [0]*(WIDTH-len(p)) for p in pages], torch.int32),
                            self.tensor([p+n for p, n in zip(bases, sizes)], torch.int32), max(sizes),
                            False if only_cache else self.tensor([n-1 for n in cu[1:]]))

    def cache_prefixes(self, prefixes):
        
        self.shared.clear()
        self.free = 0
        rows, pages = [], []
        for ids in prefixes:
            n = len(ids)//PAGE
            key = tuple(ids[:n*PAGE])
            if not n or key in self.shared:
                continue
            if n > WIDTH or self.free+n > PAGES:
                raise ValueError("Prefix exceeds page capacity")
            blocks = list(range(self.free, self.free+n))
            self.shared[key] = blocks
            self.free += n
            rows.append(key)
            pages.append(blocks)
        with self.active():
            for i in range(0, len(rows), 4):
                part = rows[i:i+4]
                self.prefill(part, [0]*len(part), pages[i:i+4], True)

    def layout(self, ids, cap, share):
        free, pages, bases, suffixes = self.free, [], [], []
        for row in ids:
            size = (len(row)+cap+PAGE-1)//PAGE
            prefix = []
            if share:
                for n in range((len(row)-1)//PAGE, 0, -1):
                    prefix = self.shared.get(tuple(row[:n*PAGE]), [])
                    if prefix:
                        break
            start = PAGE*len(prefix)
            end = free + size - len(prefix)
            if size > WIDTH or end > PAGES:
                raise ValueError(f"Page capacity exceeded: {size}, {end}")
            pages.append(prefix + list(range(free, end)))
            bases.append(start)
            suffixes.append(row[start:])
            free = end
        return pages, bases, suffixes

    def sample(self, logits, temp):
        if not temp:
            return logits.argmax(-1)

        probs = (logits / temp).softmax(-1)
        return (probs / torch.empty_like(probs).exponential_()).argmax(-1)

    def graph(self, n, temp, blocks, lengths, first):
        key = (n, temp)
        if key not in self.graphs:
            b, p, t = blocks.clone(), lengths.clone(), first.clone()
            cuq = torch.arange(n+1, device=self.device, dtype=torch.int32)
            idx = torch.arange(n, device=self.device)

            def step():
                self.slots = b[idx, p // PAGE].long()*PAGE + p % PAGE
                logits = self.forward(t, p, cuq, b, (p+1).int(), 1)
                t.copy_(self.sample(logits, temp))
                p.add_(1)

            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for _ in range(2):
                    p.copy_(lengths)
                    step()
                p.copy_(lengths)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=stream):
                    step()
            torch.cuda.current_stream().wait_stream(stream)

            self.graphs[key] = (graph, b, p, t, cuq, idx)
        graph, b, p, t, _, _ = self.graphs[key]
        b.copy_(blocks)
        p.copy_(lengths)
        t.copy_(first)
        return graph, t

    def generate(self, ids, cap, temperature=0.0, share=True, seed=None):
        if cap < 2 or not all(ids):
            raise ValueError("Empty input or cap too small")
        n = len(ids)
        pages, bases, suffixes = self.layout(ids, cap, share)
        with self.active():
            logits = []
            for i in range(0, n, 8):
                part = slice(i, i+8)
                logits.append(self.prefill(suffixes[part], bases[part], pages[part]))
            logits = torch.cat(logits)
            blocks = self.tensor([p + [0]*(WIDTH-len(p)) for p in pages], torch.int32)
            lengths = self.tensor(list(map(len, ids)))
            graph, token = self.graph(n, temperature, blocks, lengths, logits.argmax(-1))
            if seed is not None:
                torch.manual_seed(seed)
            token.copy_(self.sample(logits, temperature))
            out = torch.empty((cap, n), device=self.device, dtype=torch.long)
            out[0].copy_(token)
            eos = self.tensor(self.eos)
            for i in range(1, cap):
                graph.replay()
                out[i].copy_(token)
                if i % 32 == 31 and (out[:i+1, :, None] == eos).any(-1).any(0).all().item():
                    break
            raw = out[:i+1].T.tolist()
        return [row[:next((i+1 for i, v in enumerate(row) if v in self.eos), len(row))] for row in raw]
