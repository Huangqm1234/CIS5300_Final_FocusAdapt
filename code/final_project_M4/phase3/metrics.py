import re
from collections import Counter
from statistics import mean
from final_project_M3.src.strong_baseline import sentence_complete
from phase25.metrics import pack,macro
from .common import *

IGNORE=set('the this that those these there their they and has with are from were have for was its into also which but not one can will'.split())


def words(text):
    return re.findall(r"[a-z0-9]+",text.casefold())


def progress(row,details,article):
    info=row['structure']
    ids=row['required_topic_ids']
    bodies=[]
    for k in ids:
        span=info['section_spans'].get(k)
        body=row['generated_text'][span['start']:span['end']].partition('\n')[2].strip() if span else ''
        bodies.append(body)
    unique=Counter(tuple(words(x)) for x in bodies)
    usable=[]; complete=[]; missing=[]; ends=[]
    for topic,body in zip(article['topics'],bodies,strict=True):
        ws=words(body)
        content={w for w in ws if len(w)>2 and w not in IGNORE}
        valid=bool(len(ws)>=CFG['min_body_words'] and len(set(ws))>=CFG['min_distinct']
                   and unique[tuple(ws)]==1 and content.intersection(words(topic['text']))
                   and ws!=words(topic['label']))
        usable.append(valid)
        missing.append(not bool(ws))
        ends.append(bool(ws) and sentence_complete(body))
        complete.append(valid and ends[-1])
    n=len(ids)
    pos=ids.index(row['focus_topic_id'])
    counts=details['body_tokens']
    return dict(completed_topic_ratio=sum(complete)/n,missing_topic_ratio=sum(missing)/n,
                insufficient_ratio=1-sum(usable)/n,focus_completion=int(complete[pos]),
                sentence_completion=sum(ends)/n,completed=complete,usable=usable,ends=ends,
                body_shares=[x/sum(counts) if sum(counts) else 0. for x in counts])


def enhance(result,report,articles):
    m=result['metrics']
    m.pop('J_budget',None)
    for stats,row in zip(result['details'],report['requests'],strict=True):
        assert row['request_id']==stats['id']
        stats.update(progress(row,stats,articles[row['doc_id']]))
    for field in ('completed_topic_ratio','missing_topic_ratio','insufficient_ratio','focus_completion','sentence_completion'):
        m[field]=mean(s[field] for s in result['details'])

    m['J_search']=m['J']+CFG['alpha']*m['completed_topic_ratio']-CFG['beta']*m['insufficient_ratio']
    return result


def enrich(path,articles):
    return enhance(read(path/'result.json'),read(path/'scores.json'),articles)


def evidence(result):
    m=result['metrics']
    labels={'J':'J','FEC':'FEC','BEC':'BEC','EG':'EG','completeness':'structure','budget_utilization':'use',
        'completed_topic_ratio':'done','missing_topic_ratio':'missing','insufficient_ratio':'weak',
        'focus_completion':'focus_done','sentence_completion':'ended','truncation':'cut','generated_tokens':'length'}
    data={k:round(m[f],3) for f,k in labels.items()}
    x=min(result['details'],key=lambda v:(v['completed_topic_ratio'],v['focus_completion'],-v['insufficient_ratio']))
    data.update(focus_position=x['position'],body_tokens=x['body_tokens'],shares=[round(v,2) for v in x['body_shares']],
                ended_ok=x['ends'])
    return data
