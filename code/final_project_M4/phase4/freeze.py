from .common import *


def slate():
    hard={'Orig':H5,**{str(n):read(D/'hard'/str(n)/'best.json')['prompt'] for n in SIZES}}
    assert read(ROOT/'results_3/locked.json')['C1']==H5
    assert digest(WEIGHTS['Orig'].read_bytes())==read(ROOT/'results_3/locked.json')['checkpoints']['C2']
    models={n:dict(family='baseline',baseline=k) for n,k in BASE.items()}
    for family,methods in FAMILIES.items():
        for name in methods:
            fields=name.split('-')
            record=dict(family=family)
            if family!='hard':
                k=fields[1]
                w=WEIGHTS[k]
                record.update(soft=k,checkpoint=str(w.relative_to(ROOT)),sha256=digest(w.read_bytes()),virtual=32)
            if family!='soft':
                k=fields[-1]
                record.update(hard=k,prompt=hard[k],prompt_id=key(hard[k]))
            models[name]=record
    assert list(models)==METHODS and len(models)==19
    return models


def select(results):
    def rank(n):
        metrics=results[n]['macro']
        return (-metrics['J'],metrics['total_tokens'],pstdev(x['J'] for x in results[n]['budgets'].values()),n)
    ranks={k:sorted(v,key=rank) for k,v in FAMILIES.items()}
    wins={k:v[0] for k,v in ranks.items()}
    _,s,h=wins['hybrid'].split('-')
    return dict(winners=wins,rankings=ranks,hybrid_components=['E4-'+s,'H5-'+h],
                judge_methods=list(BASE)+list(wins.values()),best_m4=min(wins.values(),key=rank))


def main():
    assert (D/'hard/complete.json').exists() and (D/'soft/complete.json').exists()
    root=D/'freeze'
    root.mkdir(exist_ok=True)
    pin('freeze',[P/'freeze.py',P/'dev.py',P/'baseline.py',P/'common.py',ROOT/'phase3/engine.py',
        ROOT/'phase2/prompts.py',ROOT/'phase15/selection.py',ROOT/'phase25/metrics.py'])
    lock(root/'slate.json',dict(models=slate(),rules=C['selection'],budgets=B,primary='J=0.5 EFAS+0.3 EG+0.2 completeness; pair, article, equal budgets',
           source=digest((D/'manifest.json').read_bytes())))
    if not (root/'complete.json').exists():
        save(root/'complete.json',dict(locked_ns=time_ns(),sha256=digest((root/'slate.json').read_bytes())))
    print('Locked 19 configurations, selection, tie-breaks and GLIDER allocation before Dev.')

if __name__=='__main__':main()
