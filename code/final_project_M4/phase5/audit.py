from collections import Counter
import math,subprocess
import numpy as np
from safetensors.numpy import load_file
from phase4.verify import Audit4,encode,condition,tokens,parse_response,pack,select
from .tables import readcsv,short,quality,f,pp,tex
from .common import *


def close(x,y):
    if x is None or y is None:assert x==y
    else:assert math.isclose(float(x),float(y),abs_tol=1e-10), (x,y)


def reports(cfg):
    a,rr=official_data()
    audit=Audit4()
    audit.a=a
    audit.relative='test'
    manifest=read(T/'manifest.json')
    assert [x['request_id'] for x in rr]==manifest['requests']
    assert manifest['config_sha256']==sha(L)==sha(A/L.name)
    assert all(sha(M3/'data/test'/k)==h for k,h in manifest['hashes'].items())
    assert set(cfg['methods'])==set(manifest['methods'])
    for k,h in cfg['model_and_source_sha256'].items():
        path=(ROOT.parent if k.startswith('final_project') else ROOT)/k
        assert sha(path)==h,path
    for p in sorted((P/'selected').glob('*.safetensors')):
        ck=load_file(p)['prompt']
        assert ck.shape==(32,2560) and np.isfinite(ck).all()
        assert sha(p)==cfg['methods'][p.stem]['sha256']
    raw=read(T/'complete.json')['results']
    comparison=read(T/'comparison.json')['records']
    event=Counter()
    raw_tokens={r['method']+'|'+r['request_id']:r for r in readcsv(T/'tokens_by_request.csv')}
    assert len(raw_tokens)==len(raw)*128
    for n,spec in cfg['methods'].items():
        pairs=set()
        current={}
        for b in B:
            batch=subset(rr,b)
            path=T/n/str(b)
            pred=score.read_jsonl(path/'predictions.jsonl')
            report=read(path/'official.json')
            assert (path/'predictions.jsonl').stat().st_mtime_ns>=cfg['frozen_ns']
            assert len(pred)==len(report['requests'])==32 and len(report['pairs'])==16
            assert pred==aligned(pred,batch)
            assert score.summarize(report['requests'],report['pairs'])['metrics']==report['metrics']
            observed=read(path/'cost.json')
            for k,v in observed.get('hashes',{}).items():assert sha(M3/k)==v
            if 'prediction_sha256' in report['run']:assert sha(path/'predictions.jsonl')==report['run']['prediction_sha256']
            ids=set()
            for x,r,e in zip(pred,batch,report['requests'],strict=True):
                rid=r['request_id']
                ids.add(rid)
                pairs.add(r['pair_id'])
                assert x['request_id']==rid==e['request_id'] and x['generated_text']==e['generated_text']
                assert e['output_tokens']==len(tokens(audit.tok,x['generated_text']))<=b
                assert all((t['max_entailment']>=.5)==t['covered'] for t in e['facts'])
                for t in [e['judge']['FF'],e['judge']['RD'],*e['judge']['focus_relevance'].values(),
                           *(y for row in e['semantic']['ratings'] for y in row)]:
                    assert parse_response(t.get('raw_output',''))['score']==t['score']
                    event['parsed' if t['score'] is not None else 'null']+=1
                g=x['generation_metadata']
                if n in BASE:
                    audit.check_row(x,r,BASE[n],None)
                else:
                    branch={'soft':'C0','hard':'C1','hybrid':'C2'}[spec['family']]
                    msg=condition(branch,r,a[x['doc_id']],spec.get('prompt'))
                    token_ids,pos,keyhash=encode(audit.tok,branch,msg,audit.suffix)
                    assert (len(token_ids),pos,keyhash)==(g['input_tokens'],g['insert_at'],g['prompt_sha256'])
                    assert not g['enable_thinking'] and 'planning_metadata' not in x and g['checkpoint']==spec.get('sha256')
                    o=g['generated_token_ids']
                    assert len(o)==g['generated_tokens']<=g['generation_cap']==b-3
                    assert audit.tok.decode(o,skip_special_tokens=True)==x['generated_text']
                    assert not set(audit.eos).intersection(o[:-1]) and (o[-1] in audit.eos)==(g['finish_reason']=='eos')
                tr=raw_tokens[n+'|'+rid]
                parts=[x['planning_metadata'],g] if n=='M3' else list(g['topics'].values()) if 'topics' in g else [g]
                assert len(parts)==int(tr['calls'])
                assert sum(t['input_tokens'] for t in parts)==int(tr['input_tokens'])
                assert sum(len(t['generated_token_ids']) for t in parts)==int(tr['generated_tokens'])
                assert int(tr['total_tokens'])==int(tr['input_tokens'])+int(tr['generated_tokens'])
                assert int(tr['virtual_tokens'])==spec.get('virtual',0)
                event['requests']+=1
            assert len(ids)==32
            recalculated=pack(pred,dict(report,glider=False,nli=report['run']['nli'],threshold=report['run']['threshold']),audit.tok)
            m=raw[n]['budgets'][str(b)]
            stored=next(r for r in comparison if r['method']==n and r['budget']==b)
            for k in ['J','FEC','BEC','EFAS','EG','completeness','truncation','generated_tokens','input_tokens','total_tokens','budget_utilization']:
                close(m[k],recalculated['metrics'][k])
                close(m[k],stored[k])
            for k in ['TG','FF','FR','RD','J-FG']:close(stored[k],report['metrics'][k])
            for k in ['FEC','BEC','EG','BU']:
                close(stored['budget_utilization' if k=='BU' else k]*100,report['metrics'][k])
            current[b]=stored
        assert len(pairs)==64
        macro=next(r for r in comparison if r['method']==n and r['budget']=='Macro')
        for k in [*raw[n]['macro'],'TG','FR','FF','RD','J-FG']:
            vals=[x[k] for x in current.values() if x[k] is not None]
            close(macro[k],(max(vals) if k=='peak_gib' else mean(vals)) if vals else None)
        print('Test replay OK',n,round(macro['J'],6))
    return event


def check_tables(cfg):
    rows=read(T/'comparison.json')['records']
    files=sorted((A/'tables').glob('0*.csv'))
    assert len(files)==6
    main,overall,eff,abl,scale,explore=map(readcsv,files)
    for path in files:
        md=path.with_suffix('.md').read_text()
        lt=path.with_suffix('.tex').read_text()
        for r in readcsv(path):
            assert '| '+' | '.join(r.values())+' |' in md
            assert ' & '.join(map(tex,r.values())) in lt
    assert len(main)==4*len(overall)==4*len(eff)==4*len(cfg['methods'])
    for x in rows:
        n=short(x['method'])
        ma=x['budget']=='Macro'
        r=next(r for r in (overall if ma else main) if r['Method']==n and (ma or int(r['B'])==x['budget']))
        for k,v in quality(x).items():assert r[k]==v
        if ma:
            assert r['J']==f(x['J'],4) and r['E-FAS']==f(x['EFAS'],4)
            cost=next(t for t in eff if t['Method']==n)
            for k,key in zip(['Input','Summary','Plan','Generated','Total'],['input','summary','planning','generated','total']):
                assert cost[k]==f(x[key+'_tokens'],1)
            assert cost['Cut %']==pp(x['truncation']) and cost['Viol. %']==pp(x['violation'])
            for entry in abl:
                if entry['Method']==n:assert entry['J']==r['J']
    assert [x['Method'] for x in abl[:3]]==list(map(short,cfg['hybrid_components']+[cfg['winners']['hybrid']]))
    dev=read(D/'dev/complete.json')['results']
    assert select(dev)==cfg['ranking_on_dev']
    assert len(scale)==15
    for r,n in zip(scale,METHODS[4:],strict=True):
        assert r['Macro J']==f(dev[n]['macro']['J'],4)
    assert {r['Phase'] for r in explore}=={'1','1.5','2','2.5','3'}
    for row in readcsv(T/'contrasts.csv'):
        assert sum(int(row[k]) for k in ['win','tie','loss'])==16
    for p in (A/'statistics').glob('*'):
        if p.stem in ['test_hardware','test_primary_differences','test_position','test_judge_diagnostics','dev_judge_diagnostics']:continue
        if p.name.startswith('test_'):assert sha(p)==sha(T/p.name[5:])
        elif p.name.startswith('dev_'):assert sha(p)==sha(D/'dev'/p.name[4:])


def main():
    cfg=frozen()
    count=reports(cfg)
    check_tables(cfg)
    subprocess.run(['sha256sum','--quiet','-c',str(D/'logs/previous.sha256')],cwd=ROOT,check=True)
    result=dict(utc=now(),methods=list(cfg['methods']),articles=16,budgets=B,requests_per_method=128,
                pairs_per_method=64,counts=count,preexisting_files_checked=len((D/'logs/previous.sha256').read_text().splitlines()),
                tables_checked=6,passed=True)
    save(T/'audit.json',result)
    print(result)

if __name__=='__main__':main()
