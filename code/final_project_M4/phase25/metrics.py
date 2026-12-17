from statistics import mean
from collections import Counter
import re
from final_project_M3.src.strong_baseline import sentence_complete
from phase2.evaluation import measure, diagnostics
from .common import *


def limits(pred, structure):
    text = pred['generated_text']
    meta = pred['generation_metadata']
    if 'topics' in meta:
        hits, cuts = [],[]
        for topic,m in meta['topics'].items():
            end = m['finish_reason']=='cap'
            body = pred['topic_sections'][topic].split('\n',1)[-1]
            hits.append(end)
            cuts.append(end and not sentence_complete(body))
        return any(hits),any(cuts)
    end = meta['finish_reason']=='cap'
    ids = pred['required_topic_ids']
    present = structure['recognized_heading_ids']

    stopped_early = bool(present and present==ids[:len(present)] and
                         (len(present)<len(ids) or present[-1] in structure['empty_body_topic_ids']))
    return end, end and (not sentence_complete(text) or stopped_early)


def details(p,r,tok):
    s,text = r['structure'],p['generated_text']
    cap,cut=limits(p,s)
    body = []
    ids=p['required_topic_ids']
    for topic in ids:
        span=s['section_spans'].get(topic)
        value = text[span['start']:span['end']].partition('\n')[2].strip() if span else ''
        body.append(len(tok.encode(value,add_special_tokens=False)))
    units = [re.findall(r'\w+',x.casefold()) for x in r['semantic']['sentences']]
    grams = Counter(tuple(u[i:i+5]) for u in units for i in range(len(u)-4))
    rep = sum(v-1 for v in grams.values())
    unfinished = not sentence_complete(text) or any(not v for v in s['section_sentence_complete'].values())
    focus=ids.index(p['focus_topic_id'])
    return dict(id=p['request_id'],position=focus+1,body_tokens=body,focus_tokens=body[focus],
                generated=p['generation_metadata']['generated_tokens'],cap=cap,truncated=cut,
                missing=[ids.index(t)+1 for t in s['missing_topic_ids']],
                empty=[ids.index(t)+1 for t in s['empty_body_topic_ids']],unfinished=unfinished,
                repeated_5grams=rep,redundant=bool(rep or s['repeated_body_line_count']),
                length=r['output_tokens'],complete=r['metrics']['Comp.'])


def pack(rows,report,tok):
    m,pairs=measure(rows,report)
    stats=[details(p,r,tok) for p,r in zip(rows,report['requests'],strict=True)]
    byid={s['id']:s for s in stats}
    for pair in report['pairs']:
        a,b=[byid[k] for k in pair['request_ids']]
        def share(s,f):
            return s['body_tokens'][f['position']-1]/sum(s['body_tokens']) if sum(s['body_tokens']) else None
        pairs[pair['pair_id']]['section_gain']=score.swap_gain(share(a,a),share(b,a),share(b,b),share(a,b))
        pairs[pair['pair_id']]['TG']=pair['metrics']['TG']
    m.update(TG=report['metrics']['TG'],section_gain=score.mean(x['section_gain'] for x in pairs.values()),
             section_pairs=sum(x['section_gain'] is not None for x in pairs.values()),
             length_limit=mean(int(s['cap']) for s in stats),truncation=mean(int(s['truncated']) for s in stats),
             unfinished=mean(int(s['unfinished']) for s in stats),omission=mean(int(bool(s['missing'])) for s in stats),
             redundancy=mean(int(s['redundant']) for s in stats),focus_body=mean(s['focus_tokens'] for s in stats),
             total_tokens=m['input_tokens']+m['generated_tokens'])
    m['cap_hits']=sum(s['cap'] for s in stats)
    m['J_budget']=m['J']-C['penalty']*m['truncation']
    return dict(metrics=m,pairs=pairs,details=stats,errors=diagnostics(rows,report,pairs))


def evaluate(run,path,requests):
    preds=aligned(score.read_jsonl(path/'predictions.jsonl'),requests)
    dest=path/'scores.json'
    if not dest.exists():

        facts={}
        for f in run.fb.facts:
            if f['verification_status']=='verified_by_team':
                facts.setdefault(f['doc_id'],[]).append(f['claim'])
        run.fb.classifier.fill((u,c) for p in preds for u in score.split_units(p['generated_text'],
                               run.articles[p['doc_id']]['topics']) for c in facts[p['doc_id']])
        run.fb.evaluate(preds,dest)
    data=pack(preds,read(dest),run.tok)
    save(path/'result.json',data)
    return data


def macro(values):
    return {k:score.mean(v['metrics'][k] for v in values) for k in values[0]['metrics']}


def aggregate(parts):
    return dict(per_budget=parts,metrics=macro(list(parts.values())))
