import argparse
import json
from pathlib import Path
import torch
from m4.core import load_generator
from m4.generate import decode
from final_project_M3.src.token_budget import check_completion
from safetensors.torch import load_file
from .common import *


class Insert:
    def __init__(self,engine,name):
        self.engine,self.name=engine,name
        self.soft=load_file(WEIGHTS[name])['prompt'].to(engine.device,engine.model.dtype)

    def condition(self,input_ids,attention_mask):
        assert len(input_ids)==1 and attention_mask.all()
        tok=self.engine.tokenizer
        if self.name in TRAINED:
            header=tok.encode(SYSTEM_HEADER,add_special_tokens=False)
            pos=len(header)
            assert input_ids[0,:pos].tolist()==header
        else:
            suffix=tok.encode("<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",add_special_tokens=False)
            pos=input_ids.size(1)-len(suffix)
            assert input_ids[0,pos:].tolist()==suffix
        x=self.engine.model.get_input_embeddings()(input_ids)
        z=torch.cat([x[:,:pos],self.soft[None],x[:,pos:]],dim=1)
        return dict(inputs_embeds=z,attention_mask=attention_mask.new_ones(z.shape[:2]))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--method',choices=METHODS[4:],required=True)
    p.add_argument('--input',type=Path,required=True)
    args=p.parse_args()
    sample=json.loads(args.input.read_text())
    a,r=sample['article'],sample['request']
    if a['doc_id']!=r['doc_id'] or r['budget_tokens'] not in B or r['focus_topic_id'] not in r['required_topic_ids']:
        p.error('Mismatched document, focus or unsupported budget')
    sealed=read(D/'locked.json')
    name=routed(sealed['route'],r['budget_tokens']) if args.method=='C4' else args.method
    msg=condition(name,r,a,sealed['C5'] if name=='C5' else None)
    engine=load_generator()
    if name in WEIGHTS:
        assert digest(WEIGHTS[name].read_bytes())==sealed['checkpoints'][name]
    adapter=Insert(engine,name) if name in WEIGHTS else None
    text,_=decode(engine,[msg],r['budget_tokens']-3,adapter=adapter)[0]
    check_completion(engine.tokenizer,text,r['budget_tokens'],[],r['request_id'])
    print(text)


if __name__=='__main__':
    main()
