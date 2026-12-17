import json
from unittest.mock import patch
from scripts import budget_scaling as study, simple_baseline as simple, pure_strong as pure

root=study.ROOT
protocol=study.verify_protocol()
config,local,_,tok=study.model()
limit=json.loads((local/'config.json').read_text())['max_position_embeddings']
with patch.object(study,'ROOT',root/'setup/historical_preflight'):
    for split in ('dev','test'): study.reuse(split,tok,config)
previews=[]
for split in ('train','dev','test'):
    articles,requests=simple.load_inputs(study.DERIVED,split)
    for q in requests:
        article=articles[q['doc_id']]
        messages=pure.build_messages(q,article)
        prompt=tok.apply_chat_template(messages,tokenize=False,add_generation_prompt=True,enable_thinking=False)
        count=len(tok.encode(prompt,add_special_tokens=False))
        assert count+pure.generation_cap(q['budget_tokens'])<=limit
        plans=simple.section_plan(q,article,tok,'strict')
        previews.append({'split':split,'request_id':q['request_id'],'input_tokens':count,'budget':q['budget_tokens'],
                         'pure_cap':pure.generation_cap(q['budget_tokens']),'simple_equal_targets':[p['target_tokens'] for p in plans]})
study.save(root/'setup/prompt_preflight.json',{'status':'passed','context_limit':limit,'requests':previews})
print('Historical S Dev/Test: exact identity and raw streams verified. All 640 derived requests fit context.')
