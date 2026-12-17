from .summary import P,S,B,BASE,KEYS,read,rows,write
import json, math, sys
from statistics import mean
import numpy as np

def audit(stage,mode,settings):
    docs=S['groups'][stage]
    computed={r['doc']+'_'+str(r['budget']):r for r in rows(stage,mode)}
    seen=set()
    diagnostics=[]
    for b in B:
        paths=([P.parent/'phase4/results/teachers'/mode/str(b)] if mode in BASE else
               [P/'results'/stage/mode/str(b)/str(i) for i in range(0,len(docs),12)])
        for path in paths:
            sc=read(path/'scores.json')
            assert sc['version']=='FocusAdapt-V2' and not sc['glider']
            settings.add(json.dumps({k:sc[k] for k in ['version','nli','threshold']},sort_keys=True))
            req={r['request_id']:r for r in sc['requests'] if r['doc_id'] in docs}
            pred={r['request_id']:r for r in map(json.loads,(path/'predictions.jsonl').read_text().splitlines()) if r['doc_id'] in docs}
            assert req.keys()==pred.keys()
            for pair in sc['pairs']:
                if pair['request_ids'][0] not in req:continue
                items=[req[i] for i in pair['request_ids']]
                key=items[0]['doc_id']+'_'+str(b)
                assert key not in seen
                seen.add(key)
                for x in items:
                    y=pred[x['request_id']]
                    m=y['generation_metadata']
                    assert all(x[k]==y[k] for k in ['generated_text','doc_id','pair_id','focus_topic_id','required_topic_ids','budget_tokens'])
                    assert 'NLI' not in x['errors'] and m['output_tokens']==x['output_tokens']<=b
                    if mode not in BASE and mode!='lead':
                        assert m['enable_thinking']==False and m['generation_calls']==1 and len(m['generated_token_ids'])==m['generated_tokens']<=m['generation_cap']<=b
                        ix=y['required_topic_ids'].index(y['focus_topic_id'])
                        trace=y['trace']
                        diagnostics.append(dict(request=y['request_id'],budget=b,
                            qwen=sum(s[0]=='qwen' for s in trace[ix]),source=sum(s[0]=='source' for t in trace for s in t),
                            empty=sum(not t for t in trace),cap=m['finish_reason']=='cap',
                            complete=x['metrics']['Comp.'],unfinished=not all(x['structure']['section_sentence_complete'].values())))
                f,c=[mean(x['metrics'][k]/100 for x in items) for k in ['FEC','BEC']]
                e=pair['metrics']['EG']/100
                h=2*f*c/(f+c) if f+c else 0.
                a=mean(x['metrics']['Comp.'] for x in items)
                for k,v in zip(KEYS,[.5*h+.3*e+.2*a,f,c,e,h,a],strict=True):
                    assert math.isclose(computed[key][k],v,abs_tol=1e-9)
    assert seen==computed.keys()
    if diagnostics:
        write(stage+'_diagnostics.csv',diagnostics)
        print('diagnostics',len(diagnostics),{k:sum(r[k] for r in diagnostics) for k in list(diagnostics[0])[2:]},
              'zero Qwen sentences',sum(not r['qwen'] for r in diagnostics))
    return computed

def run():
    stage='confirm'
    name,=read(P/'confirm.json')['methods']
    settings=set()
    out=audit(stage,name,settings)
    docs=S['groups'][stage]
    rng=np.random.default_rng(53006)
    sample=rng.integers(0,len(docs),size=(50000,len(docs)))
    tests=[]
    for ref in BASE+['lead']:
        baseline=audit(stage,ref,settings)
        for budget in B+['macro']:
            budgets=B if budget=='macro' else [budget]
            def delta(doc,k):
                ids=[doc+'_'+str(b) for b in budgets]
                return mean(out[i][k]-baseline[i][k] for i in ids)
            diffs=np.array([delta(doc,'J') for doc in docs])
            lo,hi=np.quantile(diffs[sample].mean(axis=1),[.025,.975])
            tests.append(dict(reference=ref,budget=budget,delta=diffs.mean(),low=lo,high=hi,
                              wins=int((diffs>1e-10).sum()),ties=int((abs(diffs)<=1e-10).sum()),
                              losses=int((diffs<-1e-10).sum()),min_leave_one_out=(diffs.sum()-diffs.max())/(len(docs)-1)))
    assert len(settings)==1
    write('comparison.csv',tests)
    print(settings)
    print('Macro J improvement supported against M3 and Simple:',
          all(t['low']>0 for t in tests if t['reference'] in ('M3','Simple') and t['budget']=='macro'))

if __name__=='__main__':run()
