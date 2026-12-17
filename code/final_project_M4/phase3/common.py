from random import Random
from pathlib import Path
import os
from m4.core import ROOT,M3,data,score,aligned,digest,read_yaml,save_rows,write_metadata as save
from phase25.common import read,lock,subset,key,SOFT,P1
from final_project_M3.src import strong_v2
from phase2.prompts import messages

P25=ROOT/'results_2_5'
D=Path(os.environ.get('P3_OUT',ROOT/'results_3')).resolve()
if not (D.is_relative_to(ROOT/'results_3') or D.is_relative_to(ROOT/'runs'/'phase3')):
    raise ValueError("Choose results_3 or runs/phase3")
CFG=read_yaml(ROOT/'phase3.yaml')
B=CFG['budgets']
H5=(P25/'H5/best.txt').read_text().strip()
TEACHERS=CFG['teachers']
METHODS=['Simple','Strong V1','Strong V2','M3','E0','C0','C0-R','C1','C2','C3','C4','C5']
TRAINED=('C0-R','C3')
WEIGHTS={'E0':SOFT['E0'],'C0':SOFT['E4'],'C2':SOFT['E4'],
         **{n:D/'training'/n/f"epoch_{CFG['epochs']}.safetensors" for n in TRAINED}}
SYS=strong_v2.SYSTEM_PROMPT
C3_SYS=SYS[:SYS.index('Cover all required')]+H5+'\n\n'+SYS[SYS.index('Use only the supplied source.'):]
SYSTEM_HEADER='<|im_start|>system\n'


def condition(name,r,a,prompt=None):
    if name in ('C1','C2','C5'):
        assert name!='C5' or prompt
        return messages(a,r,prompt or H5)
    assert name in ('E0','C0','C0-R','C3')
    msg=strong_v2.build_messages(r,a)
    if name=='C3':
        msg[0]['content']=C3_SYS
    return msg


def dataset():
    old=read(P25/'manifest.json')
    articles,original=data.load_inputs(M3/'data','train')
    rows=data.derive_requests(original)
    train=old['docs']['train']
    excluded=set(old['titles'])|set(old['previously_seen'])
    assert len(train)==CFG['train_articles'] and len(excluded)==28
    val=Random(CFG['split_seed']).sample(sorted(set(articles)-excluded),CFG['validation_articles'])
    assert not excluded.intersection(val)
    route=train[-CFG['routing_articles']:]
    assert not set(route).intersection(old['previously_seen'])
    def select(docs):
        result=[]
        for b in B:
            for d in docs:
                pair=[r for r in rows if r['doc_id']==d and r['budget_tokens']==b]
                assert len(pair)==2 and pair[0]['pair_id']==pair[1]['pair_id'] and pair[0]['focus_topic_id']!=pair[1]['focus_topic_id']
                result.extend(pair)
        return result
    tr,va=select(train),select(val)
    assert [r['request_id'] for r in tr if r['budget_tokens'] in (150,300)]==old['requests']['train']
    a={k:articles[k] for k in train+val}
    paths=[ROOT/'phase3.yaml',ROOT/'phase1.yaml',P25/'manifest.json',P25/'H5/best.txt',SOFT['E4'],SOFT['E0'],
           *sorted((M3/'data/train').glob('*.jsonl')), *sorted((M3/'src').glob('*.py')),
           *sorted((ROOT/'models').glob('*/model_metadata.json'))]
    (D/'diagnostics').mkdir(exist_ok=True,parents=True)
    lock(D/'manifest.json',dict(settings=CFG,source='final_project_M3/data/train',train=train,routing=route,
        excluded_from_validation=sorted(excluded),validation=val,titles={k:x['title'] for k,x in a.items()},
        train_ids=[r['request_id'] for r in tr],val_ids=[r['request_id'] for r in va],
        hashes={str(p.relative_to(ROOT.parent)):digest(p.read_bytes()) for p in paths}))
    return a,tr,va


def trainpath(name,b):
    return D/'offline'/name.replace(' ','_')/str(b)


def validation_path(name,b):
    return D/'validation'/name.replace(' ','_')/str(b)


def routed(rule,b):
    return rule['low'] if b<=rule['threshold'] else rule['high']


def pin(stage,files):
    lock(D/'diagnostics'/f'{stage}_hashes.json',{n:digest((ROOT/n).read_bytes()) for n in files})
