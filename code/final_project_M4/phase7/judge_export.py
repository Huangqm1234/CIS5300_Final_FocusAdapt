import argparse, csv, json, hashlib, math
from collections import Counter
from pathlib import Path
from statistics import mean
P=Path(__file__).resolve().parent
R=P.parent
OUT=P/'glider'
B=(150,250,300,500)
OLD=['Simple','Strong_V1','Strong_V2','M3','C2-56-Orig']
METHODS=OLD+['lead','aligned']
METRICS=['FR','FF','RD','TG','J-FG']
PAIR={'TG','J-FG'}
UNITS={'FR':'1-5','FF':'1-5','RD':'1-5','TG':'pp','J-FG':'points'}
read=lambda p:json.loads(p.read_text())
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
def records(p):
    with p.open() as f:return list(csv.DictReader(f))
def write(p,items):
    with p.open('w',newline='') as f:
        w=csv.DictWriter(f,items[0].keys(),lineterminator='\n')
        w.writeheader()
        w.writerows(items)
def avg(items):
    values=[x for x in items if x is not None]
    return mean(values) if values else None
def val(x):return float(x) if x is not None and x!='' else None
def same(a,b):
    a,b=val(a),val(b)
    assert (a is None and b is None) or (a is not None and b is not None and math.isclose(a,b,abs_tol=1e-9)),(a,b)
def gain(aa,ab,ba,bb):
    if None in (aa,ab,ba,bb):return None
    return (aa-ab-ba+bb)/2

def historical(split):
    return R/('phase4/results/dev' if split=='dev' else 'phase5/results')

def extract(split,methods=METHODS):
    from final_project_M3.src.glider import parse_response
    OUT.mkdir(exist_ok=True)
    root=historical(split)
    checks=read(P/split/'checks.json')
    full={}; requests=[]; pairs=[]; failures=[]; configs=set()
    prior={(r['method'],r['request_id']):r for r in records(P/split/'requests.csv')}
    for method in methods:
        for b in B:
            folder=(root if method in OLD else P/'judging'/split)/method/str(b)
            raw=folder/'official.json'
            ev=read(raw)
            config=ev['run']['glider']
            configs.add(tuple(config[k] for k in ['model_id','revision','dtype','rubric_version','max_length','max_new_tokens','do_sample']))
            if method in OLD:
                assert sha(raw)==checks['hashes'][str(raw.relative_to(R))]
            else:
                h=checks['hashes'][f'phase7/runs/{split}/{method}/{b}/0/predictions.jsonl']
                assert sha(folder/'predictions.jsonl')==ev['run']['prediction_sha256']==h
                assert read(folder/'scores.json')['metrics']['EG']==ev['metrics']['EG']
                outputs={v['request_id']:v['summary'] for v in map(json.loads,(P/split/f'{method}_{b}.jsonl').read_text().splitlines())}
            full[method,b]=ev['metrics'],ev['eligibility']
            req={r['request_id']:r for r in ev['requests']}
            assert len(req)==2*checks['documents'] and len(ev['pairs'])==checks['documents']
            base={'method':method,'budget':b}
            count=Counter()
            def verify(key,rating):
                v=rating['score']
                if 'raw_output' in rating:
                    assert parse_response(rating['raw_output'])['score']==v
                if v is None:
                    err=rating.get('error') or 'missing'
                    count[key,err]+=1
                else:
                    assert type(v)==int and 1<=v<=5
                return v
            for rid,row in req.items():
                if method not in OLD:assert outputs[rid]==row['generated_text']
                m=row['metrics']; ratings=row['judge']; topic=row['focus_topic_id']
                old=prior[method,rid]
                for k in ['FEC','BEC']:same(float(old[k]),m[k]/100)
                assert int(m['Comp.'])==int(old['completeness'])
                assert row['output_tokens']==int(old['displayed'])
                rel=ratings['focus_relevance']
                assert len(rel)==2 and topic in rel
                for k,rating in rel.items():verify('FR' if k==topic else 'FR_cross',rating)
                assert m['FR']==rel[topic]['score']
                for k in ('FF','RD'):assert m[k]==verify(k,ratings[k])
                cells=[verify('topic',v) for vs in row['semantic']['ratings'] for v in vs]
                requests.append(dict(**base,request_id=rid,pair_id=row['pair_id'],focus=topic,
                        FR=m['FR'],FF=m['FF'],RD=m['RD'],FR_cross=next(v['score'] for k,v in rel.items() if k!=topic),
                        topic_valid=len(cells)-cells.count(None),topic_total=len(cells)))
            for pair in ev['pairs']:
                a,c=[req[rid] for rid in pair['request_ids']]
                ta,tc=a['focus_topic_id'],c['focus_topic_id']
                scores=pair['cross_focus_matrix']['scores']
                assert scores==[[r['judge']['focus_relevance'][t]['score'] for t in (ta,tc)] for r in (a,c)]
                shares=[r['semantic']['topic_shares'][t] for r in (a,c) for t in (ta,tc)]
                tg=gain(*shares); jfg=gain(*scores[0],*scores[1])
                same(tg,pair['metrics']['TG']);same(jfg,pair['metrics']['J-FG'])
                pairs.append(dict(**base,pair_id=pair['pair_id'],topic_a=ta,topic_b=tc,TG=tg,
                            **{'J-FG':jfg},share_aa=shares[0],share_ab=shares[1],share_ba=shares[2],share_bb=shares[3]))
            failures.extend(dict(**base,criterion=k,error=e,occurrences=n) for (k,e),n in count.items())
    assert len(configs)==1,configs
    if methods==METHODS:
        write(OUT/f'{split}_requests.csv',requests)
        write(OUT/f'{split}_pairs.csv',pairs)
        write(OUT/f'{split}_errors.csv',failures)
    return requests,pairs,full

def summarize(split,methods=METHODS,raw=False):
    if raw:requests,pairs,full=extract(split,methods)
    else:
        requests=records(OUT/f'{split}_requests.csv')
        pairs=records(OUT/f'{split}_pairs.csv')
    table=[]; common=[]; data={}
    history={(r['method'],r['budget']):r for r in records(historical(split)/'comparison.csv')}
    for method in methods:
        rows=[]
        for b in B:
            out=dict(method=method,budget=b)
            for k in METRICS:
                group=pairs if k in PAIR else requests
                ident='pair_id' if k in PAIR else 'request_id'
                vals={r[ident]:val(r[k]) for r in group if r['method']==method and int(r['budget'])==b}
                assert len(vals)==(8 if split=='dev' else 16)*(1 if k in PAIR else 2)
                data[method,b,k]=vals
                out[k]=avg(vals.values())
                out[k+'_valid']=sum(x is not None for x in vals.values())
                out[k+'_total']=len(vals)
                if raw:
                    measurements,eligible=full[method,b]
                    same(out[k],measurements[k])
                    assert out[k+'_valid']==eligible[k]['valid'] and out[k+'_total']==eligible[k]['total']
            rows.append(out)
        macro=dict(method=method,budget='Macro')
        for k in METRICS:
            macro[k]=avg(r[k] for r in rows)
            for suffix in ['_valid','_total']:macro[k+suffix]=sum(r[k+suffix] for r in rows)
        for row in [*rows,macro]:
            for k in METRICS:
                row[k+'_budgets']=sum(r[k] is not None for r in rows) if row is macro else int(row[k] is not None)
                if method in OLD:
                    prev=history[method,str(row['budget'])]
                    same(prev[k],row[k]);same(prev[k+'_valid'],row[k+'_valid'])
            table.append(row)
    if methods!=METHODS:return table
    for ref in METHODS[:-1]:
        for k in METRICS:
            for b in [*B,'Pooled']:
                both=[]
                for budget in B if b=='Pooled' else [b]:
                    x,y=data['aligned',budget,k],data[ref,budget,k]
                    assert x.keys()==y.keys()
                    both.extend((v,y[i]) for i,v in x.items() if v is not None and y[i] is not None)
                common.append(dict(reference=ref,metric=k,unit=UNITS[k],budget=b,matched=len(both),
                    aligned=avg(a for a,c in both),baseline=avg(c for a,c in both),delta=avg(a-c for a,c in both),
                    wins=sum(a>c+1e-9 for a,c in both),ties=sum(abs(a-c)<=1e-9 for a,c in both),
                    losses=sum(c>a+1e-9 for a,c in both)))
    write(OUT/f'{split}_comparison.csv',table)
    write(OUT/f'{split}_matched.csv',common)
    return table

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--raw',action='store_true')
    p.add_argument('--split',choices=['dev','test','both'],default='both')
    args=p.parse_args()
    for split in (['dev','test'] if args.split=='both' else [args.split]):
        for r in summarize(split,raw=args.raw):
            if r['budget']=='Macro':print(split,r['method'],[(k,r[k],r[k+'_valid']) for k in METRICS])
