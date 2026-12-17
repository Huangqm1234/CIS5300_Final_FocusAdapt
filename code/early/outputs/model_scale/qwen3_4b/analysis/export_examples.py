import json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[4]
BASE=ROOT/'outputs/model_scale/qwen3_4b'
for arm in ('simple_strict','strong_direct','strong_constrained'):
    for phase in ('pilot','dev','test','control'):
        folder=BASE/arm/phase
        metadata=json.loads((folder/'predictions.jsonl.meta.json').read_text())
        assert metadata['status']=='complete'
        split='test' if phase=='test' else 'dev'
        articles={r['doc_id']:r for r in map(json.loads,(ROOT/'dataset/V1/M1_Data_Submission'/split/'articles.jsonl').read_text().splitlines())}
        rows=list(map(json.loads,(folder/'predictions.jsonl').read_text().splitlines()))
        examples=[]
        for b in (150,250):
            r=next(x for x in rows if x['budget_tokens']==b);a=articles[r['doc_id']]
            examples.append({'selection':'first request at this budget in original source order','article_title':a['title'],
                             'source_url':a['source_url'],'focus_label':next(t['label'] for t in a['topics'] if t['topic_id']==r['focus_topic_id']),
                             'source_dataset':f'dataset/V1/M1_Data_Submission/{split}/articles.jsonl','unedited_prediction':r})
        with (folder/'examples.json').open('x') as stream:json.dump({'model_id':metadata['identity']['model_id'],'examples':examples},stream,indent=2,ensure_ascii=False)
print('Exported unedited examples for all twelve run folders')
