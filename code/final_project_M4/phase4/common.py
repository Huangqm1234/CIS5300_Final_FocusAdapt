import csv,json,random,re
from pathlib import Path
from statistics import mean,pstdev
from time import perf_counter,time_ns
from m4.core import ROOT,M3,score,data,digest,aligned,read_yaml,save_rows,write_metadata as save
from phase25.common import read,lock,key,SOFT,P1,subset
from phase3.common import H5
P=ROOT/'phase4'
D=P/'results'
C=read_yaml(P/'config.yaml')
B=C['budgets']
TEACH=C['teachers']
SIZES=C['sizes']
S=['Orig','32','56']
BASE={n.replace(' ','_'):n for n in TEACH}
FAMILIES={'soft':['E4-'+s for s in S],'hard':['H5-'+h for h in S],
          'hybrid':['C2-'+s+'-'+h for s in S for h in S]}
METHODS=list(BASE)+sum(FAMILIES.values(),[])
WEIGHTS={'Orig':SOFT['E4'],**{str(n):D/'soft'/str(n)/'epoch_5.safetensors' for n in SIZES}}


def table(path,rows):
    rows=list(rows)
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader()
        w.writerows(rows)


def pin(stage,files):
    lock(D/'logs'/(stage+'_sha256.json'),{str(p.relative_to(ROOT.parent)):digest(p.read_bytes()) for p in files})


def split(name='train'):
    if name not in ('train','dev'):raise ValueError(name)
    a,raw=data.load_inputs(M3/'data',name)
    rows=data.derive_requests(raw)
    return a,rows


def index_only(path):

    pattern=re.compile(rb'^\s*\{\s*"doc_id"\s*:\s*"(wiki_[0-9]+)"\s*,')
    with path.open('rb') as f:
        return [pattern.match(line[:60]).group(1).decode('ascii') for line in f]


def ordered(rows,docs):
    result=[]
    for b in B:
        for d in docs:
            pair=[r for r in rows if r['budget_tokens']==b and r['doc_id']==d]
            assert len(pair)==2 and pair[0]['pair_id']==pair[1]['pair_id'] and pair[0]['focus_topic_id']!=pair[1]['focus_topic_id']
            result.extend(pair)
    assert len(result)==len({r['request_id'] for r in result})
    return result


def setup():
    (D/'logs').mkdir(exist_ok=True,parents=True)
    ids={s:index_only(M3/'data'/s/'articles.jsonl') for s in ('train','dev','test')}
    assert [len(ids[n]) for n in ids]==[56,8,16] and len(set(sum(ids.values(),[])))==80
    a,tr=split()
    da,dv=split('dev')
    assert set(a)==set(ids['train']) and set(da)==set(ids['dev'])
    docs=random.Random(C['seed']).sample(sorted(a),56)
    groups={str(n):docs[:n] for n in SIZES}
    groups['dev']=list(da)
    requests={k:[r['request_id'] for r in ordered(dv if k=='dev' else tr,v)] for k,v in groups.items()}
    assert set(requests['32'])<set(requests['56']) and set(requests['56']).isdisjoint(requests['dev'])
    lock(D/'manifest.json',dict(seed=C['seed'],docs=groups,requests=requests,test_id_count=16,
       test_id_digest=digest(json.dumps(sorted(ids['test'])).encode()),unique_articles=80,overlap=0))
    pin('inputs',[P/'config.yaml',P/'common.py',ROOT/'phase1.yaml',ROOT/'phase25.yaml',SOFT['E0'],SOFT['E4'],
        ROOT/'results_2_5/H5/best.txt',ROOT/'results_2/H3/best.txt',*sorted((M3/'src').glob('*.py')),
        *sorted((M3/'configs').glob('*.yaml')),*sorted((M3/'prompts').glob('*.txt')),
        *sorted((M3/'data/train').glob('*.jsonl')),*sorted((M3/'data/dev').glob('*.jsonl')),
        *sorted((ROOT/'models').glob('*/model_metadata.json'))])
    print('validated ID counts 56 / 8 / 16, zero overlap. Requests', {k:len(v) for k,v in requests.items()})


def group(size):
    m=read(D/'manifest.json')
    docs=m['docs'][str(size)]
    a,rows=split('dev' if size=='dev' else 'train')
    r=ordered(rows,docs)
    assert [x['request_id'] for x in r]==m['requests'][str(size)]
    return {k:a[k] for k in docs},r


def cost(rows):
    return {k:sum(x['generation_metadata'][k]+x.get('planning_metadata',{}).get(k,0) for x in rows)
            for k in ['input_tokens','generated_tokens']}

if __name__=='__main__':setup()
