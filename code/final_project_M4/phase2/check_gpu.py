import torch
from time import perf_counter
from m4.core import load_generator, split, read_yaml, ROOT
from m4.generate import render, decode, strong_v2
from .decoder import Decoder


@torch.inference_mode()
def main():
    engine = load_generator()
    tok = engine.tokenizer
    d = Decoder(engine)
    articles, tr, _ = split(read_yaml(ROOT/"phase1.yaml"))
    msgs = [strong_v2.build_messages(r, articles[r["doc_id"]]) for r in tr]
    ids = [tok.encode(render(tok, m), add_special_tokens=False) for m in msgs]
    d.cache_prefixes([r[:-96] for r in ids])
    ref = decode(engine, msgs[:2], 10)
    for cached in (False, True):
        x = d.generate(ids[:2], 10, share=cached)
        print("cache", cached, "first", x, "ref", [r[1]["generated_token_ids"] for r in ref])
        if any(y != r[1]["generated_token_ids"] for y,r in zip(x,ref)):
            raise RuntimeError("Greedy token mismatch")
    t=perf_counter()
    x = d.generate(ids*4, 32)
    print("batch 64",perf_counter()-t, "seconds", x[:1],torch.cuda.max_memory_allocated())
    assert x[:16] == x[16:32] == x[32:48] == x[48:]
    for i in range(2):
        t=perf_counter()
        y=d.generate(ids*4, 64)
        print("batch 64",perf_counter()-t,"seconds",y[0][:10])
        assert all(r == s[:32] for r,s in zip(x,y))
    sample = d.generate([ids[0]]*4, 20, temperature=0.8, seed=8)
    assert sample == d.generate([ids[0]]*4, 20, temperature=0.8, seed=8)
    print("samples", len(set(map(tuple, sample))))
    print("check passed")


if __name__ == "__main__":
    main()
