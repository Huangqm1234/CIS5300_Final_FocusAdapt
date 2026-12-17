import csv, json, hashlib, sys
from pathlib import Path
from statistics import mean
import numpy as np
P=Path(__file__).resolve().parent
R=P.parent
B=[150,250,300,500]
OLD=['Simple','Strong_V1','Strong_V2','M3','C2-56-Orig']
NAMES=OLD+['lead','aligned']
KEYS='J FEC BEC EG EFAS completeness input generated total displayed calls'.split()
read=lambda p:json.loads(p.read_text())
lines=lambda p:list(map(json.loads,p.read_text().splitlines()))
def write(p,items):
    with p.open('w',newline='') as f:
        w=csv.DictWriter(f,items[0].keys(),lineterminator='\n')
        w.writeheader()
        w.writerows(items)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def check(x,y):assert abs(x-y)<1e-8,(x,y)
def norm(t):return ' '.join(t.split())

def collect(split):
    from tokenizers import Tokenizer
    tok=Tokenizer.from_file(str(R/'models/Qwen3-4B/tokenizer.json'))
    protocol=read(P/'protocol.json')
    for f,h in protocol['sha256'].items():assert sha(R.parent/f)==h
    for f,h in protocol['frozen']['files'].items():assert sha(R/'phase6'/f)==h
    docs=protocol['doc_ids'][split]
    arts={a['doc_id']:a for a in lines(R.parent/'final_project_M3/data'/split/'articles.jsonl')}
    hist=R/('phase4/results/dev' if split=='dev' else 'phase5/results')
    new=P/'runs'/split
    out=P/split
    out.mkdir(exist_ok=True)
    records=[]
    audit=dict(split=split,documents=len(docs),requests=8*len(docs),checked_spans=0,changed=0,focus_changed=0,empty_sections=0,cap_hits=0,violations=0,hashes={})
    settings=set()
    for b in B:
        raw=lines(new/'drafts'/str(b)/'0/predictions.jsonl')
        req={r['request_id']:r for r in raw}
        ref={r['request_id']:r for r in lines(new/'lead'/str(b)/'0/predictions.jsonl')}
        assert len(req)==len(raw)==2*len(docs)
        for name in NAMES:
            if name in OLD and not (hist/name).is_dir():
                with (out/'requests.csv').open() as f:
                    records.extend(r for r in csv.DictReader(f) if r['method']==name and int(r['budget'])==b)
                continue
            path=hist/name/str(b) if name in OLD else new/name/str(b)/'0'
            sc=path/('official.json' if name in OLD else 'scores.json')
            pred=path/'predictions.jsonl'
            data=read(sc)
            run=data.get('run',data)
            settings.add((data['version'],run['nli']['revision'],run['threshold']))
            for f in (pred,sc):audit['hashes'][str(f.relative_to(R))]=sha(f)
            measurements={r['request_id']:r for r in data['requests']}
            predictions={p['request_id']:p for p in lines(pred)}
            assert req.keys()==measurements.keys()==predictions.keys()
            outputs=[]
            for rid,p in predictions.items():
                r=measurements[rid]
                assert all(p[k]==req[rid][k]==r[k] for k in ('doc_id','pair_id','required_topic_ids','focus_topic_id','budget_tokens'))
                assert r['generated_text']==p['generated_text'] and 'NLI' not in r['errors']
                g=p['generation_metadata']
                plan=p.get('planning_metadata',{})
                cost=lambda k:g[k]+plan.get(k,0)
                displayed=len(tok.encode(p['generated_text'],add_special_tokens=False).ids)
                assert displayed==g['output_tokens']==r['output_tokens']<=b
                if name not in OLD:
                    assert g['generation_calls']==int(name=='aligned')
                    if name=='aligned':
                        assert not g['enable_thinking'] and 0<len(g['generated_token_ids'])==g['generated_tokens']<=int(.68*b)
                        assert tok.decode(g['generated_token_ids'],skip_special_tokens=True)==req[rid]['draft']
                        assert g['generated_token_ids']==req[rid]['meta']['generated_token_ids']
                        audit['cap_hits']+=g['finish_reason']=='cap'
                        other=ref[rid]
                        f=r['required_topic_ids'].index(r['focus_topic_id'])
                        audit['changed']+=other['generated_text']!=p['generated_text']
                        audit['focus_changed']+=other['trace'][f]!=p['trace'][f]
                    rendered=[]
                    for t,trace in zip(arts[r['doc_id']]['topics'],p['trace'],strict=True):
                        for origin,j,s in trace:
                            assert origin=='source' and norm(s) in norm(t['text']),(rid,s)
                        if name=='aligned':
                            audit['checked_spans']+=len(trace)
                            audit['empty_sections']+=not trace
                        rendered.append('### '+t['label']+'\n'+' '.join(v[2] for v in trace))
                    assert '\n\n'.join(rendered)==p['generated_text']
                    outputs.append(dict(request_id=rid,**({'draft':req[rid]['draft'],'prompt_sha256':g['prompt_sha256']} if name=='aligned' else {}),summary=p['generated_text']))
                f=r['focus_topic_id']
                other,=[q['focus_topic_id'] for q in raw if q['pair_id']==r['pair_id'] and q['request_id']!=rid]
                m=r['metrics']
                check(m['FEC'],r['essential_coverage_by_topic'][f])
                calls=len(g.get('topics',{})) or (g['generation_calls'] if name not in OLD else 1+int(bool(plan)))
                records.append(dict(method=name,budget=b,doc=r['doc_id'],pair_id=r['pair_id'],request_id=rid,
                    FEC=m['FEC']/100,BEC=m['BEC']/100,other_focus_coverage=r['essential_coverage_by_topic'][other]/100,
                    completeness=int(m['Comp.']),input=cost('input_tokens'),generated=cost('generated_tokens'),
                    total=cost('input_tokens')+cost('generated_tokens'),displayed=displayed,calls=calls))
            if outputs:(out/f'{name}_{b}.jsonl').write_text(''.join(json.dumps(x,ensure_ascii=False)+'\n' for x in outputs))
    assert len(settings)==1
    audit['scorer']=list(settings)[0]
    if not hist.is_dir():audit['baseline_source']='previously exported requests.csv'
    (out/'checks.json').write_text(json.dumps(audit,indent=2)+'\n')
    write(out/'requests.csv',records)

def summarize(split):
    path=P/split
    docs=read(P/'protocol.json')['doc_ids'][split]
    with (path/'requests.csv').open() as f:records=list(csv.DictReader(f))
    assert len(records)==len(NAMES)*len(docs)*8
    result=[]
    pairs={}
    for m in NAMES:
        for b in B:
            for d in docs:
                two=[x for x in records if x['method']==m and x['doc']==d and int(x['budget'])==b]
                assert len(two)==2 and len({r['request_id'] for r in two})==2 and len({r['pair_id'] for r in two})==1
                avg=lambda k:mean(float(x[k]) for x in two)
                f,c=avg('FEC'),avg('BEC')
                h=2*f*c/(f+c) if f+c else 0
                eg=f-avg('other_focus_coverage')
                j=.5*h+.3*eg+.2*avg('completeness')
                z=dict(method=m,budget=b,doc=d,pair_id=two[0]['pair_id'],J=j,FEC=f,BEC=c,EG=eg,EFAS=h,
                       **{k:avg(k) for k in KEYS[5:]})
                base=R/('phase4/results/dev' if split=='dev' else 'phase5/results')
                src=(base/m/str(b) if m in OLD else P/'runs'/split/m/str(b)/'0')/'result.json'
                if src.exists():
                    old=read(src)['pairs'][z['pair_id']]
                    for key in KEYS[:6]:check(z[key],old[key])
                pairs[m,b,d]=z
        for b in [*B,'Macro']:
            zz=[v for (n,x,d),v in pairs.items() if n==m and (b=='Macro' or x==b)]
            result.append(dict(method=m,budget=b,pairs=len(zz),**{k:mean(z[k] for z in zz) for k in KEYS}))
    write(path/'pairs.csv',list(pairs.values()))
    write(path/'comparison.csv',result)
    rng=np.random.default_rng(53007)
    ind=rng.integers(0,len(docs),size=(50000,len(docs)))
    comparisons=[]
    for ref in NAMES[:-1]:
        for b in [*B,'Macro']:
            delta=np.array([mean(pairs['aligned',x,d]['J']-pairs[ref,x,d]['J'] for x in (B if b=='Macro' else [b])) for d in docs])
            lo,hi=np.quantile(delta[ind].mean(axis=1),[.025,.975])
            comparisons.append(dict(reference=ref,budget=b,delta=delta.mean(),lo=lo,hi=hi,wins=int(sum(delta>1e-9)),
                                    ties=int(sum(abs(delta)<=1e-9)),losses=int(sum(delta<-1e-9))))
    write(path/'paired.csv',comparisons)
    write(path/'articles.csv',[dict(doc=d,**{m:mean(pairs[m,b,d]['J'] for b in B) for m in NAMES}) for d in docs])
    print(split,[(r['method'],round(r['J'],5)) for r in result if r['budget']=='Macro'])
if __name__=='__main__':
    for split in ('dev','test'):
        if '--raw' in sys.argv:collect(split)
        summarize(split)
