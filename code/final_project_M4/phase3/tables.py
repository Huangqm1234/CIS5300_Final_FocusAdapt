import csv
import json
from statistics import mean,pstdev
from .common import *
from .metrics import enrich

COLUMNS='J EFAS FEC BEC EG completeness budget_utilization length_limit truncation completed_topic_ratio missing_topic_ratio insufficient_ratio focus_completion sentence_completion text_tokens virtual_tokens input_tokens summary_tokens planning_tokens generated_tokens total_tokens displayed_tokens latency_s batch_s'.split()
CONTRASTS=[('C2','C0'),('C2','C1'),('C3','C0-R'),('C0-R','C0'),('C3','C2'),('C4','C0'),('C4','C1'),('C5','C1')]


def table(name,rows):
    rows=list(rows)
    keys=list(dict.fromkeys(k for r in rows for k in r))
    path=D/name
    path.parent.mkdir(exist_ok=True,parents=True)
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def token_cost(predictions):
    return {k:sum(p['generation_metadata'][k]+p.get('planning_metadata',{}).get(k,0) for p in predictions)
            for k in ('input_tokens','generated_tokens')}


def offline(articles):
    costs=[]
    r=read(D/'route.json')
    table('routing.csv',[dict(**v['rule'],**v['by_budget'],macro_J=v['J'],selected=v['rule']==r['chosen']) for v in r['records']])
    sel=read(D/'selection.json')
    table('teacher_selection.csv',[dict(pair_id=k,weight=sel['weights'][k],
        **{f'J_{n}':x for n,x in p['scores'].items()},**{a:v for a,v in p.items() if a!='scores'}) for k,p in sel['pairs'].items()])
    teachers=[]
    for b in B:
        for n in TEACHERS+['C0','C2']:
            path=trainpath(n,b)
            data=enrich(path,articles)
            preds=score.read_jsonl(path/'predictions.jsonl')
            cost=read(path/'cost.json')
            for reused,part in [(True,preds[:cost['cached']]),(False,preds[cost['cached']:])]:
                if part:
                    costs.append(dict(stage='calibration' if n in ('C0','C2') else 'teacher',method=n,budget=b,
                         reused=reused,requests=len(part),**token_cost(part),generation_s=None if reused else cost['batch_seconds']))
            if n in TEACHERS:
                teachers.append(dict(method=n,budget=b,**data['metrics']))
        winners=[v for v in sel['pairs'].values() if v['budget']==b]
        teachers.append(dict(method='Selected',budget=b,**{f:mean(v[f] for v in winners)
                        for f in ('J','EFAS','FEC','BEC','EG','completeness')}))
    table('teachers.csv',teachers)
    epochs=[]
    for name in TRAINED:
        root=D/'training'/name
        steps=score.read_jsonl(root/'steps.jsonl')
        hist=score.read_jsonl(root/'epochs.jsonl')
        epochs.extend(dict(method=name,**r) for r in hist)
        costs.append(dict(stage='gradient updates',method=name,requests=2*len(steps),reused=False,
                  logical_training_input=sum(x['logical_input_tokens'] for x in steps),
                  target_tokens=sum(sum(x['target_tokens']) for x in steps),
                  processed_positions=sum(x['processed_positions'] for x in steps),
                  update_s=sum(x['seconds'] for x in steps),fit_s=read(root/'result.json')['training_seconds']))
    table('training.csv',epochs)
    candidates=[]; draws=[]; curve=[]
    root=D/'search'
    for i in range(CFG['iterations']+1):
        if i==0:
            best=read(root/'seed.json')
            items=[best]
        else:
            data=read(root/str(i)/'round.json')
            best=data['best']
            items=data['candidates']
            opt=read(root/str(i)/'optimizer.json')
            draws.extend(dict(iteration=i,draw=j+1,**{k:v for k,v in x.items() if k!='generated_token_ids'})
                         for j,x in enumerate(opt['samples']))
            costs.append(dict(stage='optimizer',method='C5',iteration=i,requests=len(opt['samples']),reused=False,
                input_tokens=data['optimizer_input'],generated_tokens=data['optimizer_output'],search_round_s=data['seconds']))
        curve.append(dict(iteration=i,id=best['id'],J=best['metrics']['J'],J_search=best['metrics']['J_search'],
                          **{f'J_{b}':best['budgets'][str(b)]['J'] for b in B}))
        for x in items:
            for b,m in [*x['budgets'].items(),('Macro',x['metrics'])]:
                candidates.append(dict(iteration=i,id=x['id'],budget=b,prompt=x['prompt'],instruction_tokens=x['instruction_tokens'],**m))
                if i and b!='Macro':
                    costs.append(dict(stage='candidate',method='C5',iteration=i,id=x['id'],budget=b,requests=32,
                                      reused=False,input_tokens=round(m['input_tokens']*32),generated_tokens=round(m['generated_tokens']*32)))
    table('search_candidates.csv',candidates)
    table('search_proposals.csv',draws)
    table('convergence.csv',curve)
    table('offline_cost.csv',costs)


def export():
    articles,_,_=dataset()
    offline(articles)
    plans=read(D/'schedule.json')
    raw=read(D/'complete.json')['results']
    docs=read(D/'manifest.json')['validation']
    comparison=[]; pairs=[]; details=[]; stability=[]; ablation=[]
    by_doc={}
    failures=[]
    for n,v in raw.items():
        scores=[]
        for b,m in [*v['budgets'].items(),('Macro',v['macro'])]:
            comparison.append(dict(method=n,budget=b,**{k:m[k] for k in COLUMNS}))
            if b=='Macro':
                continue
            scores.append(m['J'])
            method=plans[b][n]
            path=validation_path(method,b)
            out=read(path/'summary.json')
            rows=score.read_jsonl(path/'predictions.jsonl')
            for i in range(0,len(rows),2):
                p,q=rows[i:i+2]
                d,e=out['details'][i:i+2]
                failures.append(dict(method=n,budget=b,doc=p['doc_id'],pair_id=p['pair_id'],
                    identical_swap=p['generated_text']==q['generated_text'],
                    mean_first_body_tokens=mean(z['body_tokens'][0] for z in (d,e)),
                    mean_missing=mean(z['missing_topic_ratio'] for z in (d,e)),
                    mean_finished=mean(z['completed_topic_ratio'] for z in (d,e)),
                    mean_focus_finished=mean(z['focus_completion'] for z in (d,e)),
                    repeated=sum(z['redundant'] for z in (d,e))))
                pid=p['pair_id']
                pair=out['pairs'][pid]
                by_doc[n,b,p['doc_id']]=pair['J']
                pairs.append(dict(method=n,executed=method,budget=b,doc=p['doc_id'],pair_id=pid,**pair))
            for p,d in zip(rows,out['details'],strict=True):
                details.append(dict(method=n,executed=method,budget=b,doc=p['doc_id'],focus=p['focus_topic_id'],
                          **{k:json.dumps(v) if isinstance(v,list) else v for k,v in d.items()}))
        stability.append(dict(method=n,macro=mean(scores),minimum=min(scores),maximum=max(scores),std_budget=pstdev(scores)))
        for doc in docs:
            by_doc[n,'Macro',doc]=mean(by_doc[n,str(b),doc] for b in B)
    table('comparison.csv',comparison)
    table('pairs.csv',pairs)
    table('swap_diagnostics.csv',failures)
    table('sections.csv',details)
    table('stability.csv',stability)
    for x,y in CONTRASTS+[(x,'M3') for x in METHODS if x!='M3']:
        for b in [*map(str,B),'Macro']:
            def metrics(k):
                return raw[k]['macro'] if b=='Macro' else raw[k]['budgets'][b]
            u,v=metrics(x),metrics(y)
            ds=[by_doc[x,b,d]-by_doc[y,b,d] for d in docs]
            loo=[mean(ds[:i]+ds[i+1:]) for i in range(len(ds))]
            ablation.append(dict(method=x,reference=y,budget=b,**{'delta_'+k:u[k]-v[k] for k in COLUMNS},
                 saved_generated=1-u['generated_tokens']/v['generated_tokens'],saved_total=1-u['total_tokens']/v['total_tokens'],
                 win=sum(z>1e-10 for z in ds),tie=sum(abs(z)<=1e-10 for z in ds),loss=sum(z< -1e-10 for z in ds),
                 leave_one_out_min=min(loo),leave_one_out_max=max(loo)))
    table('ablation.csv',ablation)
    macro=[r for r in comparison if r['budget']=='Macro']
    for x in macro:
        for col in ('total_tokens','generated_tokens','latency_s'):
            x['frontier_'+col]=not any(y[col]<=x[col] and y['J']>=x['J'] and (y[col]<x[col] or y['J']>x['J']) for y in macro)
    table('pareto.csv',macro)
    examples(articles,by_doc,docs,plans)


def examples(articles,by_doc,docs,plans):
    lines=['# 同文双焦点案例','', '固定对比 C3 与 C0-R、C2 与 C1、C5 与 C1。分别展示配对 J 差值最大和最小的文章。保留不完整的原文。','']
    for x,y in [('C3','C0-R'),('C2','C1'),('C5','C1')]:
        diffs=[(by_doc[x,str(b),d]-by_doc[y,str(b),d],str(b),d) for b in B for d in docs]
        for label,(delta,b,d) in [('最大',max(diffs)),('最小',min(diffs))]:
            a=articles[d]
            lines.extend([f"## {x} 与 {y} 差值{label} · {a['title']} · B={b} · ΔJ {delta:+.4f}",''])
            for n in (y,x):
                path=validation_path(plans[b][n],b)
                out=read(path/'summary.json')
                rows=score.read_jsonl(path/'predictions.jsonl')
                pid=next(p['pair_id'] for p in rows if p['doc_id']==d)
                v=out['pairs'][pid]
                lines.extend([f"### {n} · {pid} · J {v['J']:.4f} · EG {v['EG']:+.4f} · FEC {v['FEC']:.3f} · BEC {v['BEC']:.3f}",''])
                for p,s in zip(rows,out['details'],strict=True):
                    if p['doc_id']==d:
                        focus=a['topics'][s['position']-1]['label']
                        lines.extend([f"焦点 {focus}，正文 Token {s['body_tokens']}，完成比例 {s['completed_topic_ratio']:.2f}，截断估计 {s['truncated']}。",
                                      '','```text',p['generated_text'],'```',''])
    (D/'cases.md').write_text('\n'.join(lines))


if __name__=='__main__':
    export()
