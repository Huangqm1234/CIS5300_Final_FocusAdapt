import torch
from transformers import AutoTokenizer
from phase25.nli import CachedNLI
from m4.feedback import Feedback
from .glider_batch import BatchJudge
from .common import *


def collect(judge,rows,articles,tok):

    for i in range(0,len(rows),2):
        pair=rows[i:i+2]
        assert pair[0]['pair_id']==pair[1]['pair_id']
        a=articles[pair[0]['doc_id']]
        for p in pair:
            text=p['generated_text']
            topics=[t for t in a['topics'] if t['topic_id'] in p['required_topic_ids']]
            score.semantic_distribution(score.split_units(text,topics),topics,tok,judge)
            score.judge_score(judge,'FF',dict(original_document=score.source_document(a),summary=text))
            score.judge_score(judge,'RD',dict(summary=text))
            row=dict(**p,judge={'focus_relevance':{}})
            for q in pair:score.focus_rating(judge,row,a,q['focus_topic_id'])


@torch.inference_mode()
def run_judges(split_name,methods,root,log,articles,requests):
    log.mkdir(exist_ok=True,parents=True)
    tok=AutoTokenizer.from_pretrained(ROOT/'models/Qwen3-4B',local_files_only=True)
    existing=[]
    jobs=[]
    for n in methods:
        for b in B:
            path=root/n/str(b)
            if (path/'official.json').exists():
                existing.append(path)
            else:jobs.append((path,aligned(score.read_jsonl(path/'predictions.jsonl'),subset(requests,b))))
    start=perf_counter()
    if not jobs:return
    judge=BatchJudge(log/'ratings')
    for path in existing:judge.import_exact(read(path/'official.json'))
    for path,rows in jobs:collect(judge,rows,articles,tok)
    print('GLIDER pending',len(judge.pending),'jobs',len(jobs))
    judge.process()
    fb=Feedback(tok,articles)
    fb.classifier=CachedNLI(fb.classifier)
    fb.facts=score.read_jsonl(M3/'data'/split_name/'facts.jsonl')
    assert set(f['doc_id'] for f in fb.facts)==set(articles)
    claims={}
    for f in fb.facts:
        if f['verification_status']=='verified_by_team':
            claims.setdefault(f['doc_id'],[]).append(f['claim'])
    for path,preds in jobs:
        fb.classifier.fill((u,c) for p in preds for u in score.split_units(p['generated_text'],
                         articles[p['doc_id']]['topics']) for c in claims[p['doc_id']])
        out=score.evaluate(preds,fb.facts,list(articles.values()),tok,fb.classifier,judge,fb.threshold)
        old=read(path/'scores.json')
        for field in ['FEC','BEC','EG','BU','Comp.']:
            assert out['metrics'][field]==old['metrics'][field],(field,path)
        for ev,prior in zip(out['requests'],old['requests'],strict=True):
            assert ev['facts']==prior['facts'] and ev['structure']==prior['structure']
        out['run']=dict(glider=judge.meta,nli=fb.classifier.metadata,threshold=fb.threshold,
                    scoring_sha256=digest((M3/'src/score.py').read_bytes()),glider_sha256=digest((M3/'src/glider.py').read_bytes()),
                    prediction_sha256=digest((path/'predictions.jsonl').read_bytes()))
        save(path/'official.json',out)
        print('official',path.parent.name,path.name,out['eligibility']['TG'])
    save(log/'time.json',dict(seconds=perf_counter()-start,requests=judge.calls,unique=len(judge.lookups),
         cached=judge.counts,peak_bytes=torch.cuda.max_memory_allocated(),config=judge.meta))


def main():
    start=read(D/'dev/selection.json')
    assert (D/'dev/complete.json').exists()
    pin('judge',[P/'judge.py',P/'glider_batch.py',P/'models/glider/model_metadata.json'])
    methods=start['judge_methods']
    run_judges('dev',methods,D/'dev',D/'judge',*group('dev'))
    for n in methods:
        for b in B:assert (D/'dev'/n/str(b)/'official.json').exists()
    save(D/'judge/complete.json',dict(methods=methods,completed_ns=time_ns()))

if __name__=='__main__':main()
