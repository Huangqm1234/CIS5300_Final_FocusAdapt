import json
from pathlib import Path
import sys
import yaml
ROOT=Path(__file__).resolve().parents[4]
sys.path.insert(0,str(ROOT))
from scripts import simple_baseline as simple, strong_baseline as direct, iterative_strong as constrained
from scripts.score import load_output_tokenizer
config=yaml.safe_load((ROOT/'configs/model_qwen3_4b.yaml').read_text())
local,_=simple.check_model_config(config)
tok,_=load_output_tokenizer(local,config)
experiment=json.loads((ROOT/'outputs/model_scale/qwen3_4b/constrained_exp022.json').read_text())
limit=json.loads((local/'config.json').read_text())['max_position_embeddings']
result={}
for split in ('dev','test'):
    articles,requests=simple.load_inputs(ROOT/'dataset/V1/M1_Data_Submission',split)
    rows=[]
    for r in requests:
        article=articles[r['doc_id']]
        prompts=[('D',direct.build_messages(r,article),r['budget_tokens']-3),
                 ('C',constrained.build_messages(r,article,experiment),r['budget_tokens']-3)]
        prompts += [('S',simple.build_messages(r,article,plan,'strict'),plan['generation_cap'])
                    for plan in simple.section_plan(r,article,tok,'strict')]
        for arm,messages,cap in prompts:
            text=tok.apply_chat_template(messages,tokenize=False,add_generation_prompt=True,enable_thinking=False)
            n=len(tok.encode(text,add_special_tokens=False))
            assert n+cap<=limit
            rows.append({'request_id':r['request_id'],'arm':arm,'input_tokens':n,'cap':cap})
    result[split]={'model_context_limit':limit,'no_input_truncation':True,'rows':rows}
with (ROOT/'outputs/model_scale/qwen3_4b/setup/context_audit.json').open('x') as stream: json.dump(result,stream,indent=2)
for split,value in result.items(): print(split,len(value['rows']),'prompts, max input',max(r['input_tokens'] for r in value['rows']))
