from collections import Counter
import numpy as np
import yaml
from .common import *
from .freeze import select

JUDGE=['TG','FR','FF','RD','J-FG']
COMPARE=['J','FEC','BEC','EG','completeness','EFAS','truncation','generated_tokens','total_tokens']
ORIGINAL={'soft':'E4-Orig','hard':'H5-Orig','hybrid':'C2-Orig-Orig'}


def export_metrics(root,raw):
    records=[]; paired=[]; elig=[]; coverage={}
    for n,v in raw.items():
        per=[]
        for b in B:
            f=root/n/str(b)
            judged=(f/'official.json').exists()
            report=read(f/('official.json' if judged else 'scores.json'))
            pred=score.read_jsonl(f/'predictions.jsonl')
            m=v['budgets'][str(b)]
            info=read(f/'result.json')
            for r in pred[::2]:
                x=info['pairs'][r['pair_id']]
                entry=dict(method=n,doc=r['doc_id'],pair_id=r['pair_id'],budget=b,**x)
                ev=next(e for e in report['pairs'] if e['pair_id']==r['pair_id'])
                entry.update(TG=ev['metrics']['TG'],**{'J-FG':ev['metrics']['J-FG']})
                paired.append(entry)
            assert abs(m['J']-mean(x['J'] for x in info['pairs'].values()))<1e-12
            unit=report['units']
            valid={**report['eligibility'],'Comp.':dict(valid=len(pred),total=len(pred),missing=0)}
            for k in score.METRIC_ORDER:
                value=report['metrics'][k]
                if k=='Comp.':value=value['passed']/value['total']
                if k in JUDGE and not judged:assert value is None and valid[k]['valid']==0
                elig.append(dict(method=n,budget=b,metric=k,value=value,
                             unit=unit[k] if k!='Comp.' else 'ratio',judged=judged,**valid[k]))
            costinfo=read(f/'cost.json')
            per.append(dict(method=n,budget=b,**m,**{k:report['metrics'][k] for k in JUDGE},
                            glider=judged,source=costinfo['source'],gpu=costinfo['gpu'],
                            **{k+'_valid':valid[k]['valid'] for k in score.METRIC_ORDER}))
        macro=dict(method=n,budget='Macro',**v['macro'],**{k:score.mean(x[k] for x in per) for k in JUDGE},
               glider=all(x['glider'] for x in per),source=per[0]['source'],gpu=sorted(set(g for x in per for g in x['gpu'])),
               **{k+'_valid':sum(x[k+'_valid'] for x in per) for k in score.METRIC_ORDER})
        records.extend(per+[macro])
        coverage[n]=macro['glider']
    table(root/'comparison.csv',records)
    table(root/'pairs.csv',paired)
    table(root/'eligibility.csv',elig)
    save(root/'comparison.json',dict(records=records,coverage=coverage))
    return records,paired


def statistics(root,raw,paired,comparisons):
    docs=sorted(set(r['doc'] for r in paired))
    lookup={(r['method'],r['doc'],r['budget']):r['J'] for r in paired}
    assert len(lookup)==len(raw)*len(B)*len(docs)
    articles=[]
    for n in raw:
        for d in docs:
            vals=[lookup[n,d,b] for b in B]
            lookup[n,d,'Macro']=mean(vals)
            articles.append(dict(method=n,doc=d,**dict(zip(map(str,B),vals)),J=mean(vals),
                 delta_M3=mean(vals)-mean(lookup['M3',d,b] for b in B)))
    table(root/'articles.csv',articles)
    config=C['selection']
    rng=np.random.default_rng(config['bootstrap_seed'])
    draws=rng.integers(len(docs),size=(config['bootstrap_draws'],len(docs)))
    stats=[]; loo=[]
    for x,y in dict.fromkeys(comparisons):
        if x==y:continue
        for b in [*B,'Macro']:
            def values(k):
                return raw[k]['macro'] if b=='Macro' else raw[k]['budgets'][str(b)]
            diffs=np.array([lookup[x,d,b]-lookup[y,d,b] for d in docs])
            dist=diffs[draws].mean(axis=1)
            lo,hi=np.quantile(dist,[.025,.975])
            gaps=(diffs.sum()-diffs)/(len(docs)-1)
            delta={f'delta_{k}':values(x)[k]-values(y)[k] for k in COMPARE}
            assert abs(diffs.mean()-delta['delta_J'])<1e-10
            stats.append(dict(method=x,reference=y,budget=b,**delta,ci_low=float(lo),ci_high=float(hi),
                win=int(sum(diffs>1e-10)),tie=int(sum(abs(diffs)<=1e-10)),loss=int(sum(diffs< -1e-10)),
                loo_min=float(gaps.min()),loo_max=float(gaps.max()),
                generation_saving=1-values(x)['generated_tokens']/values(y)['generated_tokens'],
                total_saving=1-values(x)['total_tokens']/values(y)['total_tokens']))
            loo.extend(dict(method=x,reference=y,budget=b,omit=d,delta_J=float(gap)) for d,gap in zip(docs,gaps))
    table(root/'contrasts.csv',stats)
    table(root/'leave_one_out.csv',loo)
    table(root/'stability.csv',[dict(method=n,macro=v['macro']['J'],sd=pstdev(x['J'] for x in v['budgets'].values()),
          minimum=min(x['J'] for x in v['budgets'].values()),maximum=max(x['J'] for x in v['budgets'].values())) for n,v in raw.items()])


def dev_pairs(selected):
    comparisons=[(x,'M3') for x in METHODS]
    for s in S:
        for h in S:
            n=f'C2-{s}-{h}'
            comparisons.extend([(n,'E4-'+s),(n,'H5-'+h),(n,ORIGINAL['hybrid'])])
    for family,ranked in selected['rankings'].items():
        comparisons.extend((ranked[0],n) for n in ranked[1:])
    for group in ['E4','H5']:
        comparisons.extend([(group+'-56',group+'-32'),(group+'-56',group+'-Orig'),(group+'-32',group+'-Orig')])
    w=selected['winners']
    return comparisons+[(w['hybrid'],w['soft']),(w['hybrid'],w['hard']),(w['soft'],w['hard']),('C2-56-56','C2-32-32')]


def offline():
    from phase15.selection import ORDER
    from phase25.common import INIT
    counters=[]; teacher_rows=[]; curves=[]; proposals=[]; candidates=[]; losses=[]; costs=[]; targets=[]
    for n in TEACH:
        for b in B:
            info=read(D/'teachers'/n.replace(' ','_')/str(b)/'cost.json')
            chunks=info['chunks']
            costs.append(dict(stage='teachers',size='shared',method=n,budget=b,cached=info['cached'],new=info['new'],
                input_tokens=sum(x['input_tokens'] for x in chunks),generated_tokens=sum(x['generated_tokens'] for x in chunks),
                generation_s=sum(x['batch_seconds'] for x in chunks)))
    for size in SIZES:
        root=D/'soft'/str(size)
        chosen=read(root/'selection.json')
        for pid,v in chosen['pairs'].items():
            targets.append(dict(size=size,pair_id=pid,weight=chosen['weights'][pid],**{k:x for k,x in v.items() if k!='teachers'},
                                **{'J_'+k:x for k,x in v['teachers'].items()}))
        for budget in [*B,'Macro']:
            rows=[x for x in chosen['pairs'].values() if budget=='Macro' or x['budget']==budget]
            cnt=Counter(x['winner'] for x in rows)
            for n in ORDER:
                counters.append(dict(size=size,budget=budget,teacher=n,selected=cnt[n],pairs=len(rows),share=cnt[n]/len(rows)))
            teacher_rows.append(dict(size=size,budget=budget,**{n:mean(x['teachers'][n] for x in rows) for n in ORDER},
                              selected=mean(x['J'] for x in rows),**{k:mean(x[k] for x in rows) for k in ['EG','FEC','BEC','completeness','EFAS']}))
        losses.extend(dict(size=size,**x) for x in score.read_jsonl(root/'epochs.jsonl'))
        steps=score.read_jsonl(root/'steps.jsonl')
        costs.append(dict(stage='soft',size=size,method=f'E4-{size}',seconds=read(root/'done.json')['seconds'],
                steps=len(steps),logical_train_input=sum(x['input_tokens'] for x in steps),supervised=sum(x['target_tokens'] for x in steps)))
        for it in range(6):
            path=D/'hard'/str(size)/str(it)
            info=read(path/'round.json')
            candidates_this=info['candidates']
            winner=info['best']
            curves.append(dict(size=size,iteration=it,best_id=winner['id'],J=winner['metrics']['J'],
                         round_best=max(x['metrics']['J'] for x in candidates_this),**{k:v['J'] for k,v in winner['budgets'].items()}))
            parts=[]
            for x in candidates_this:
                for b,v in [*x['budgets'].items(),('Macro',x['metrics'])]:
                    candidates.append(dict(size=size,iteration=it,id=x['id'],budget=b,prompt=x['prompt'],
                        instruction_tokens=x['instruction_tokens'],**{k:v[k] for k in ['J','FEC','BEC','EG','completeness','EFAS','budget_utilization','generated_tokens','input_tokens']}))
                parts.extend(read(p) for p in (D/'hard'/str(size)/'candidates'/x['id']).glob('*/part_*.json'))
            if it:
                for i,s in enumerate(read(path/'optimizer.json')['samples']):
                    proposals.append(dict(size=size,iteration=it,draw=i+1,**{k:v for k,v in s.items() if k!='generated_token_ids'}))
            costs.append(dict(stage='hard',size=size,method=f'H5-{size}',iteration=it,
                        cached=sum(len(x['reused']) for x in parts),new=sum(x['new'] for x in parts),
                        input_tokens=sum(x['input_tokens'] for x in parts)+info['optimizer_input'],
                        generated_tokens=sum(x['generated_tokens'] for x in parts)+info['optimizer_output'],
                        optimizer_input=info['optimizer_input'],optimizer_output=info['optimizer_output'],seconds=info['seconds']))
    for k,rows in [('teacher_distribution',counters),('teacher_quality',teacher_rows),('training',losses),
                   ('convergence',curves),('proposals',proposals),('candidates',candidates),('offline_cost',costs),('targets',targets)]:
        table(D/(k+'.csv'),rows)


def final_config(selection,raw):
    frozen=read(D/'freeze/slate.json')
    names=list(dict.fromkeys([*BASE,*selection['winners'].values(),*selection['hybrid_components'],ORIGINAL['hybrid']]))
    chosen=selection['winners']
    out=P/'selected'
    out.mkdir(exist_ok=True)
    for n in names:
        spec=frozen['models'][n]
        if 'checkpoint' in spec:
            (out/('E4-'+spec['soft']+'.safetensors')).write_bytes((ROOT/spec['checkpoint']).read_bytes())
        if 'hard' in spec:
            (out/('H5-'+spec['hard']+'.txt')).write_text(spec['prompt']+'\n')
    cfg=dict(phase='Phase 4',selection_split='dev',frozen_after_dev=True,model=read_yaml(M3/'configs/model_qwen3_4b.yaml'),
       scoring=read_yaml(M3/'configs/scoring.yaml'),judge_dtype='float16',budgets=B,
       selection_rule=frozen['rules'],winners=chosen,hybrid_components=selection['hybrid_components'],
       primary=selection['best_m4'],methods={n:frozen['models'][n] for n in names},
       macro_J_dev={n:raw[n]['macro']['J'] for n in names},
       freeze_sha256=digest((D/'freeze/slate.json').read_bytes()),selection_sha256=digest((D/'dev/selection.json').read_bytes()),
       generation=dict(new_methods='one greedy pass',virtual_position='before user im_end',thinking=False,cap='B-3'))
    path=P/'FROZEN_FINAL_CONFIG.yaml'
    if path.exists():assert read_yaml(path)==cfg
    else:path.write_text(yaml.safe_dump(cfg,sort_keys=False,allow_unicode=True))
    save(out/'best_hybrid.json',cfg['methods'][chosen['hybrid']])
    lock(out/'sha256.json',{p.name:digest(p.read_bytes()) for p in [path,*sorted(out.glob('*.safetensors')),*sorted(out.glob('*.txt')),out/'best_hybrid.json']})


def main():
    raw=read(D/'dev/complete.json')['results']
    selection=read(D/'dev/selection.json')
    assert select(raw)==selection
    _,paired=export_metrics(D/'dev',raw)
    statistics(D/'dev',raw,paired,dev_pairs(selection))
    offline()
    final_config(selection,raw)
    (D/'analysis').mkdir(exist_ok=True)
    save(D/'analysis/complete.json',selection)

if __name__=='__main__':main()
