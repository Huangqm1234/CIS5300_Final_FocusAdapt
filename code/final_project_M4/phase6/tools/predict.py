import sys,json
from pathlib import Path
from types import SimpleNamespace
import torch
from m4.core import load_generator,digest
from phase25.runtime import Decoder
from phase25.generation import continuation
from phase6.compose import focus_prompt,assemble
from final_project_M3.src.token_budget import check_completion

@torch.inference_mode()
def predict(a,r):
    root=Path(__file__).resolve().parents[1]
    config=json.loads((root/'confirm.json').read_text())
    for f,h in config['files'].items():
        if digest((root/f).read_bytes())!=h:raise ValueError(f'Changed file {f}')
    mode,=config['methods']
    b=r['budget_tokens']
    assert b in (150,250,300,500) and a['doc_id']==r['doc_id']
    assert r['required_topic_ids']==[t['topic_id'] for t in a['topics']]
    assert r['focus_topic_id'] in r['required_topic_ids']
    engine=load_generator()
    run=SimpleNamespace(tok=engine.tokenizer,d=Decoder(engine))
    (draft,m),=continuation(run,[focus_prompt(a,r)],int(b*.68),'focus')
    summary,trace=assemble(run.tok,a,r,draft,.58,mode)
    n=check_completion(run.tok,summary,b,[],r['request_id'])
    return dict(method=mode,request_id=r['request_id'],generated_text=summary,output_tokens=n,
                missing=[t['label'] for t,z in zip(a['topics'],trace,strict=True) if not z],
                draft=draft,generation_metadata=m,trace=trace)

if __name__=='__main__':
    x=json.load(sys.stdin)
    print(json.dumps(predict(x['article'],x['request']),ensure_ascii=False))
