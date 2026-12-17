from time import perf_counter
import torch
from m4.core import load_generator
from m4.feedback import Feedback
from m4.soft import SoftPrompt
from m4.generate import render,strong_v2
from .common import *
from .nli import CachedNLI


@torch.inference_mode()
def main():
    a,tr,_ = dataset()
    e = load_generator()
    tok = e.tokenizer
    adapter = SoftPrompt(e,P1)
    adapter.load(SOFT['E0'])
    assert torch.equal(adapter.prompt,adapter.initial)
    ids = tok.encode(INIT,add_special_tokens=False)
    actual = (ids*2)[:32]
    emb = e.model.get_input_embeddings()
    real = emb(torch.tensor(actual,device=e.device))
    assert torch.equal(real.float(),adapter.prompt)
    msg = strong_v2.build_messages(tr[0],a[tr[0]['doc_id']])
    t = render(tok,msg)
    x = tok([t],add_special_tokens=False,return_tensors='pt').to(e.device)
    inp = adapter.condition(**x)['inputs_embeds']
    z, _ = adapter.split_prefix(**x)
    manual = z[0].tolist()+actual+adapter.suffix.tolist()
    assert torch.equal(inp,emb(torch.tensor([manual],device=e.device)))
    msg[1]['content']+=INIT
    text_ids=tok.encode(render(tok,msg),add_special_tokens=False)
    print('E0',len(ids),len(manual),len(text_ids),flush=True)
    audit=dict(original=INIT,ids=ids,effective_ids=actual,effective_text=tok.decode(actual),shape=list(real.shape),
               max_difference=(real.float()-adapter.prompt).abs().max().item(),full_input_equal=True,
               original_text_input_equal=manual==text_ids,extra_positions=len(text_ids)-x['input_ids'].shape[1],
               checkpoint_sha256=digest(SOFT['E0'].read_bytes()))
    save(OUT/'diagnostics/e0.json',audit)
    fb=Feedback(tok,a)
    c=CachedNLI(fb.classifier)
    stored=read(OLD/'train'/key(H3)/'scores.json')
    pairs=[(sent,f['claim']) for row in stored['requests'][:4] for f in row['facts'] for sent in row['semantic']['sentences']]
    print('NLI',len(pairs),flush=True)
    start=perf_counter()
    ref=list(fb.classifier.predict(pairs))
    print('reference',perf_counter()-start,flush=True)
    for _ in range(2):
        start=perf_counter()
        c.cache.clear()
        val=list(c.predict(pairs))
        delta=max(abs(x[0]-y[0]) for x,y in zip(val,ref,strict=True))
        flips=sum((x[0]>=.5)!=(y[0]>=.5) for x,y in zip(val,ref))
        print('cached',perf_counter()-start,delta,flips,flush=True)
        assert not flips and delta<.001
    save(OUT/'diagnostics/nli.json',dict(pairs=len(pairs),delta=delta,flips=flips))
    print('passed',flush=True)

if __name__=='__main__':
    main()
