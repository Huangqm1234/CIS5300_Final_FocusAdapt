from collections import Counter
from .common import *
from .tables import readcsv

def hardware():
    known={}
    for filename in sorted((M3/'outputs').glob('*/predictions/**/*.meta.json')):
        data=read(filename)
        for entry in data.get('attempts',[data]):
            uuid=entry.get('runtime',{}).get('gpu_uuid')
            gp=entry.get('environment',{}).get('gpus',[])
            if uuid and len(gp)==1:
                if uuid in known:assert known[uuid]['name']==gp[0]['name']
                known[uuid]=dict(name=gp[0]['name'],evidence=str(filename.relative_to(M3)))
    lines=[]
    for n in frozen()['methods']:
        for b in B:
            cost=read(T/n/str(b)/'cost.json')
            if n in BASE:
                file=next(f for f in cost['hashes'] if f.endswith('.meta.json'))
                info=read(M3/file)
                uuid=info.get('attempts',[info])[-1]['runtime']['gpu_uuid']
                context=known.get(uuid,{})
                gen_gpu=context.get('name','N/A')
                source=context.get('evidence','unknown')
            else:
                gen_gpu=cost['gpu'][0]
                source='current GPU allocation'
            lines.append(dict(method=n,budget=b,generator_gpu=gen_gpu,source=source,latency_s=cost['latency_s'],
                        peak_allocated_gib=cost['peak_bytes']/2**30,batch=cost['batch_size']))
    table(A/'statistics/test_hardware.csv',lines)


def diagnostics():
    primary=frozen()['primary']
    records=read(T/'comparison.json')['records']
    lines=[]
    for row in records:
        b=row['budget']
        x=next(z for z in records if z['budget']==b and z['method']==primary)
        if row['method']==primary:continue
        delta=dict(method=primary,reference=row['method'],budget=b)
        for k in ['FEC','BEC','EG','budget_utilization','completeness','truncation','length_limit','violation']:
            delta[k+'_pp']=100*(x[k]-row[k])
        for k in ['TG','FR','FF','RD','J-FG','EFAS','J','generated_tokens','total_tokens','latency_s','peak_gib']:
            delta[k+('_pp' if k=='TG' else '_delta')]=x[k]-row[k] if x[k]!=None and row[k]!=None else None
        for k in ['generated_tokens','total_tokens','latency_s']:
            delta[k+'_saved_percent']=100*(1-x[k]/row[k]) if row[k] else None
        lines.append(delta)
    table(A/'statistics/test_primary_differences.csv',lines)
    for partition,d,roles in [('test',T,list(frozen()['methods'])),('dev',D/'dev',read(D/'dev/selection.json')['judge_methods'])]:
        counts=[]
        for n in roles:
            for b in B:
                data=read(d/n/str(b)/'official.json')
                reason=Counter()
                for e in data['requests']:
                    for k,items in [('topic',[z for v in e['semantic']['ratings'] for z in v]),('FR',e['judge']['focus_relevance'].values()),
                                    ('FF',[e['judge']['FF']]),('RD',[e['judge']['RD']])]:
                        for z in items:
                            reason[k,'valid' if z['score'] is not None else z.get('error') or 'no score',z.get('output_tokens')==1024]+=1
                counts.extend(dict(method=n,budget=b,criterion=k,result=why,reached_limit=hit,calls=c) for (k,why,hit),c in reason.items())
        table(A/'statistics'/(partition+'_judge_diagnostics.csv'),counts)
    totals=[]
    for s in (4,5):
        path=ROOT/f'phase{s}/results/judge'
        time=read(path/'time.json')
        calls=Counter()
        for p in sorted((path/'ratings').glob('batch*.jsonl')):
            for r in score.read_jsonl(p):
                calls.update(dict(decodes=1,input=r['input_tokens'],generated=r['output_tokens'],unparsed=int(r['score']==None)))
        totals.append(dict(panel='Dev' if s==4 else 'Test',logical_calls=sum(time['requests'].values()),
                           unique=time['unique'],**calls,final_run_s=time['seconds'],final_peak_gib=time['peak_bytes']/2**30))
    table(A/'statistics/judge_cost.csv',totals)

def positions():
    rows=[]
    for n in frozen()['methods']:
        for b in B:
            d=T/n/str(b)
            stats=read(d/'result.json')['details']
            ev=read(d/('official.json' if (d/'official.json').exists() else 'scores.json'))['requests']
            for x,r in zip(stats,ev,strict=True):
                assert x['id']==r['request_id']
                rows.append(dict(method=n,budget=b,request_id=x['id'],position=x['position'],
                                 focus_heading_missing=int(x['position'] in x['missing']),any_heading_missing=int(bool(x['missing'])),
                                 truncated=int(x['truncated']),FEC=r['metrics']['FEC']/100,focus_tokens=x['focus_tokens']))
    table(A/'statistics/test_position.csv',rows)


if __name__=='__main__': 
    positions()
    hardware()
    diagnostics()
