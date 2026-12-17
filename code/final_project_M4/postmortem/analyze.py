import csv,json
from pathlib import Path
from statistics import mean
from collections import defaultdict
OUT=Path(__file__).resolve().parent
M=OUT.parent
D=M/'phase4/results'
T=M/'phase5/results'
B=[150,250,300,500]
C='C2-56-Orig'
methods=['Simple','M3',C,'H5-Orig','E4-56','E4-Orig','C2-Orig-Orig']
def read(p):return json.loads(p.read_text())
def rows(p):return [json.loads(l) for l in p.read_text().splitlines()]
def dump(name,r):
    with (OUT/(name+'.csv')).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=r[0]);w.writeheader();w.writerows(r)
def eq(x,y):assert abs(x-y)<1e-9,(x,y)
def group(data,b):return [x for x in data if b=='Macro' or x['budget']==b]
def means(data,keys):return {k:mean(x[k] for x in data) for k in keys}
def targets():
    base=D/'soft/56'
    train=read(base/'selection.json')
    data=rows(base/'targets.jsonl')
    lookup={}
    for n,dirname in [('simple','Simple'),('strong_v1','Strong_V1'),('strong_v2','Strong_V2'),('m3','M3')]:
        for b in B:
            folder=D/'teachers'/dirname/str(b)
            for p,d in zip(rows(folder/'predictions.jsonl'),read(folder/'result.json')['details'],strict=True):
                assert d['id']==p['request_id']
                lookup[n,d['id']]=(p,d)
    audit=[]
    for p in data:
        pid=p['pair_id']; entry=train['pairs'][pid]
        t=entry['winner']
        ref,d=lookup[t,p['request_id']]
        assert ref['generated_text']==p['generated_text']
        b=p['budget_tokens']
        audit.append(dict(budget=b,id=p['request_id'],winner=t,weight=train['weights'][pid],missing=int(bool(d['missing'])),
             cut=int(d['truncated']),unfinished=int(d['unfinished']),invalid=int(not d['complete']),length=d['length'],
             over_student_cap=int(d['length']>b-3),simple=int(t=='simple'),zero_EG=int(abs(entry['EG'])<1e-9),
             incomplete_or_cut=int(not d['complete'] or d['truncated']),eg=entry['EG']))
    assert len(audit)==448
    dump('target_rows',audit)
    teachers=[]
    for t in ['simple','strong_v1','strong_v2','m3']:
        items=[v for v in audit if v['winner']==t]
        teachers.append(dict(teacher=t,requests=len(items),weight_share=sum(v['weight'] for v in items)/448,
                         missing=sum(v['missing'] for v in items),invalid=sum(v['invalid'] for v in items),
                         cut=sum(v['cut'] for v in items),EG=mean(v['eg'] for v in items)))
    dump('teachers',teachers)
    r=[]
    for b in [*B,'Macro']:
        a=group(audit,b)
        r.append(dict(budget=b,n=len(a),**means(a,list(a[0])[3:]),weight_share=sum(t['weight'] for t in a)/len(audit)))
    dump('target_summary',r)
def panels():
    panel=[]; decomp=[]; comparisons=[]
    for split,root in [('Dev',D/'dev'),('Test',T)]:
        for n in methods:
            for b in B:
                folder=root/n/str(b)
                q=read(folder/'result.json')
                s=read(folder/('official.json' if (folder/'official.json').exists() else 'scores.json'))
                by={r['request_id']:r for r in s['requests']}
                detail={d['id']:d for d in q['details']}
                for pair in s['pairs']:
                    x,y=pair['request_ids']
                    pid=pair['pair_id']
                    stats=q['pairs'][pid]
                    for i,j in [(x,y),(y,x)]:
                        a,c=by[i],by[j]
                        d,e=detail[i],detail[j]
                        k=a['focus_topic_id']
                        loc=d['position']-1
                        self_cov=a['essential_coverage_by_topic'][k]/100
                        swap_cov=c['essential_coverage_by_topic'][k]/100
                        gain=self_cov-swap_cov
                        eq(self_cov,a['metrics']['FEC']/100)
                        panel.append(dict(split=split,method=n,budget=b,doc=a['doc_id'],request=i,pair=pid,position=loc+1,
                           headings=len(d['body_tokens']),first_two=sum(d['body_tokens'][:2]),focus_len=d['focus_tokens'],
                           other_len=e['body_tokens'][loc],extra=d['focus_tokens']-e['body_tokens'][loc],
                           FEC=self_cov,other_coverage=swap_cov,EG=gain,missing_focus=int(loc+1 in d['missing']),
                           missing_any=int(bool(d['missing'])),cut=int(d['truncated']),complete=int(d['complete']),
                           finish=int(not d['unfinished']),length=d['length'],BEC=a['metrics']['BEC']/100,
                           EFAS=stats['EFAS'],J=stats['J']))
                    eq(mean(x['EG'] for x in panel[-2:]),stats['EG'])
        for n in methods:
            data=[x for x in panel if x['split']==split and x['method']==n]
            for b in [*B,'Macro']:
                a=group(data,b)
                summary=means(a,list(data[0])[7:])
                eq(summary['J'],.5*summary['EFAS']+.3*summary['EG']+.2*summary['complete'])
                comparisons.append(dict(split=split,method=n,budget=b,n=len(a),**summary,
                    extra_positive=sum(x['extra']>0 for x in a),extra_without_gain=sum(x['extra']>0 and x['EG']<=0 for x in a)))
        for ref in methods:
            if ref==C:continue
            for b in [*B,'Macro']:
                u,v=[next(x for x in comparisons if x['split']==split and x['budget']==b and x['method']==n) for n in [C,ref]]
                delta=[w*(u[k]-v[k]) for k,w in zip(['EFAS','EG','complete'],[.5,.3,.2])]
                eq(sum(delta),u['J']-v['J'])
                decomp.append(dict(split=split,reference=ref,budget=b,J_gap=sum(delta),harmonic=delta[0],focus=delta[1],structure=delta[2]))
    dump('directional',panel);dump('panels',comparisons);dump('contributions',decomp)
    gaps=[]
    for b in [*B,'Macro']:
        for ref in ['Simple','M3']:
            a,c=[[x for x in group(panel,b) if x['split']=='Test' and x['method']==n] for n in (C,ref)]
            diff={v['request']:v for v in c}
            for tag,fn in [('both_complete',lambda x,y:x['complete'] and y['complete']),('both_uncut',lambda x,y:not x['cut'] and not y['cut']),('missing_focus',lambda x,y:x['missing_focus']),('focus_present',lambda x,y:not x['missing_focus'])]:
                pairs=[(v,diff[v['request']]) for v in a if fn(v,diff[v['request']])]
                if pairs:
                    gaps.append(dict(budget=b,reference=ref,condition=tag,n=len(pairs),total=len(a),
                        FEC_M4=mean(x['FEC'] for x,y in pairs),FEC_ref=mean(y['FEC'] for x,y in pairs),
                        contribution=sum(x['FEC']-y['FEC'] for x,y in pairs)/len(a)))
    dump('focus_gaps',gaps)


def pool():
    
    stats=[]; opts=[]
    sel=read(D/'soft/56/selection.json')
    train=rows(D/'soft/56/targets.jsonl')
    for b in B:
        ids=defaultdict(list)
        for x in train:
            if x['budget_tokens']==b:ids[x['pair_id']].append(x['request_id'])
        for pid in ids:assert len(ids[pid])==2
        assert len(ids)==56
        traces={}
        for t,name in [('simple','Simple'),('strong_v1','Strong_V1'),('strong_v2','Strong_V2'),('m3','M3')]:
            scored=read(D/'teachers'/name/str(b)/'result.json')
            summary={d['id']:d for d in scored['details']}
            for pid,keys in ids.items():
                p=[summary[i] for i in keys]
                traces[pid,t]=dict(complete=all(r['complete'] for r in p),clean=all(r['complete'] and not r['truncated'] for r in p),
                                     positive=scored['pairs'][pid]['EG']>0)
        for pid in ids:
            winner=sel['pairs'][pid]['winner']
            options=[v for (key,t),v in traces.items() if key==pid]
            best=traces[pid,winner]
            opts.append(dict(budget=b,pair=pid,teacher=winner,chosen_complete=int(best['complete']),chosen_clean=int(best['clean']),
                       any_clean=int(any(x['clean'] for x in options)),any_clean_positive=int(any(x['clean'] and x['positive'] for x in options)),
                       chosen_clean_positive=int(best['clean'] and best['positive'])))
    dump('pool_pairs',opts)
    for b in [*B,'Macro']:
        items=group(opts,b)
        stats.append(dict(budget=b,n=len(items),**{k:sum(x[k] for x in items) for k in list(items[0])[3:]}))
    dump('pool_summary',stats)

def search():
    records=[]
    with (D/'candidates.csv').open() as f:items=list(csv.DictReader(f))
    for n in ['32','56']:
        for b in ['150','250','300','500','Macro']:
            sample=[v for v in items if v['budget']==b and v['size']==n]
            seeds=[v for v in sample if not int(v['iteration'])]
            proposals=[v for v in sample if int(v['iteration'])]
            assert len(seeds)==4 and len(proposals)==20
            records.append(dict(size=n,budget=b,seed_best=max(float(v['J']) for v in seeds),
                                new_best=max(float(v['J']) for v in proposals),new_mean=mean(float(v['J']) for v in proposals),
                                starts_focus_on_the=sum(x['prompt'].lower().startswith('focus on the ') for x in proposals),
                                min_complete=min(float(v['completeness']) for v in proposals),
                                max_complete=max(float(v['completeness']) for v in proposals)))
    dump('search_summary',records)

def attribution():
    with (OUT/'contributions.csv').open() as f:
        diff={(x['split'],x['budget']):float(x['J_gap']) for x in csv.DictReader(f) if x['reference']=='M3'}
    loss=diff['Dev','Macro']-diff['Test','Macro']
    contrib=[]
    for b in map(str,B):
        d,t=diff['Dev',b],diff['Test',b]
        contrib.append(dict(budget=b,dev_gap=d,test_gap=t,shift=(t-d)/4,share=(d-t)/(4*loss)))
    eq(sum(v['shift'] for v in contrib),-loss)
    dump('reversal',contrib)
    with (OUT/'directional.csv').open() as f:
        samples=[x for x in csv.DictReader(f) if x['split']=='Test' and x['method']==C]
    with (T/'complete.json').open() as f:
        actual=json.load(f)['results']
    eq(mean(float(v['J']) for v in samples),actual[C]['macro']['J'])
    diagnostics=[]
    for budgets in [[150],[150,250],B]:
        count=sum(not int(v['complete']) and int(v['budget']) in budgets for v in samples)
        delta=.2*count/len(samples)
        diagnostics.append(dict(budgets=str(budgets),incomplete=count,mechanical_J_change=delta,
                                fixed_other_terms_J=actual[C]['macro']['J']+delta))
    dump('structure_arithmetic',diagnostics)

if __name__=='__main__':
    targets()
    pool()
    search()
    panels()
    attribution()
