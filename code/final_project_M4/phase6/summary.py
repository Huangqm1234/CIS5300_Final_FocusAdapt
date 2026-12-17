import csv, json, sys, hashlib
from pathlib import Path
from statistics import mean
P=Path(__file__).resolve().parent
read=lambda p:json.loads(p.read_text())
S=read(P/'split.json')
B=S['budgets']
BASE=['M3','Simple','Strong_V1','Strong_V2']
KEYS=['J','FEC','BEC','EG','EFAS','completeness']

def rows(stage,mode):
    docs=S['groups'][stage]
    for b in B:
        if mode in BASE:
            folders=[P.parent/'phase4/results/teachers'/mode/str(b)]
        else:
            folders=[P/'results'/stage/mode/str(b)/str(i) for i in range(0,len(docs),12)]
        pairs={}
        preds={}
        for folder in folders:
            res=read(folder/'result.json')
            pairs.update(res['pairs'])
            for line in (folder/'predictions.jsonl').read_text().splitlines():
                r=json.loads(line)
                if r['doc_id'] not in docs:continue
                assert r['budget_tokens']==b
                preds.setdefault(r['pair_id'],[]).append(r)
        assert len(preds)==len(docs)
        for doc in docs:
            pid=f'{doc}_b{b}_p1'
            pair=preds[pid]
            assert len(pair)==len({r['focus_topic_id'] for r in pair})==2
            assert all(r['doc_id']==doc for r in pair)
            def tokens(k):
                return mean(r['generation_metadata'][k]+r.get('planning_metadata',{}).get(k,0) for r in pair)
            assert all(r['generation_metadata']['output_tokens']<=b for r in pair)
            core={k:pairs[pid][k] for k in KEYS}
            assert abs(core['J']-(.5*core['EFAS']+.3*core['EG']+.2*core['completeness']))<1e-10
            yield dict(method=mode,budget=b,doc=doc,**core,generated=tokens('generated_tokens'),
                       total=tokens('generated_tokens')+tokens('input_tokens'),
                       displayed=mean(r['generation_metadata']['output_tokens'] for r in pair),
                       cap=mean(r['generation_metadata']['finish_reason']=='cap' for r in pair),
                       calls=mean(r['generation_metadata'].get('generation_calls',len(r['generation_metadata'].get('topics',{})) or 1+int('planning_metadata' in r)) for r in pair))

def write(name,data):
    with (P/name).open('w') as f:
        w=csv.DictWriter(f,fieldnames=data[0])
        w.writeheader()
        w.writerows(data)

def summary(stage,methods):
    data=[]
    results=[]
    for mode in BASE+methods:
        rr=list(rows(stage,mode))
        data+=rr
        for b in B+['macro']:
            part=[x for x in rr if b=='macro' or x['budget']==b]
            m={k:mean(x[k] for x in part) for k in KEYS+['generated','total','displayed','cap','calls']}
            results.append(dict(method=mode,budget=b,**m))
            print(mode,b,*(round(m[k],4) for k in KEYS+['generated','cap']))
    write(stage+'_pairs.csv',data)
    write(stage+'.csv',results)
    return results

def freeze(stage,methods):
    plan=dict(methods=methods,files={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in
                                    [*sorted(P.glob('*.py')),P/'split.json']})
    dest=P/(stage+'.json')
    if dest.exists():assert read(dest)==plan
    else:dest.write_text(json.dumps(plan,indent=2)+'\n')

if __name__=='__main__':
    stage=sys.argv[1]
    methods=sys.argv[2:] if stage=='pilot' else read(P/(stage+'.json'))['methods']
    results=summary(stage,methods if stage=='pilot' else methods+['lead'])
    if stage=='select':
        best=min([x for x in results if x['method'] in methods and x['budget']=='macro'],
                 key=lambda x:(-x['J'],x['total'],x['method']))
        freeze('confirm',[best['method']])
