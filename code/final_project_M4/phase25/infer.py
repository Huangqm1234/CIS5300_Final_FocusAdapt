import argparse
import json
from pathlib import Path
from final_project_M3.src.strong_baseline import generation_cap
from final_project_M3.src.token_budget import check_completion
from m4.generate import decode
from m4.core import load_generator
from phase2.prompts import messages
from .common import OUT, ARMS, B, C


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--arm',choices=ARMS,default='H6')
    parser.add_argument('--input',required=True,type=Path)
    args=parser.parse_args()
    x=json.loads(args.input.read_text())
    a,r=x['article'],x['request']
    if r['doc_id']!=a['doc_id'] or r['focus_topic_id'] not in r['required_topic_ids'] or r['budget_tokens'] not in B:
        parser.error('Inconsistent request or unsupported budget')
    prompt=(OUT/args.arm/'best.txt').read_text().strip()
    e=load_generator()
    assert len(e.tokenizer.encode(prompt,add_special_tokens=False))<=C['max_instruction_tokens']
    text,_=decode(e,[messages(a,r,prompt)],generation_cap(r['budget_tokens']))[0]
    check_completion(e.tokenizer,text,r['budget_tokens'],[],r['request_id'])
    print(text)


if __name__=='__main__':
    main()
