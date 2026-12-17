from collections import Counter
from phase4.analysis import export_metrics,statistics,JUDGE
from .common import *

def short(n):
    return n.replace('_',' ').replace('Orig','O')

def readcsv(path):
    with path.open() as f:return list(csv.DictReader(f))

def tex(v):
    mapping={'&':r'\&','%':r'\%','_':r'\_','#':r'\#','~':r'\textasciitilde{}','<':r'$<$','>':r'$>$'}
    return ''.join(mapping.get(c,c) for c in str(v))

def f(x,d=2):
    return 'N/A' if x is None else f'{x:.{d}f}'

def pp(v):
    return f(100*v)

def triple(i,slug,caption,rows,first=1):
    dest=A/'tables'/f'{i:02d}_{slug}'
    keys=list(rows[0])
    table(dest.with_suffix('.csv'),rows)
    md=[f'## {caption}','','| '+' | '.join(keys)+' |','|'+'|'.join(['---']*first+['---:']*(len(keys)-first))+'|']
    tab=[r'\begin{table*}[t]',r'\centering\small',r'\setlength{\tabcolsep}{3.1pt}',r'\renewcommand{\arraystretch}{1.02}',
         r'\resizebox{\textwidth}{!}{%',r'\begin{tabular}{@{}'+'l'*first+'r'*(len(keys)-first)+r'@{}}',r'\toprule',
         ' & '.join(tex(k) for k in keys)+r' \\',r'\midrule']
    if i==1:
        tab[2]=r'\setlength{\tabcolsep}{4.9pt}'
        tab[3]=r'\renewcommand{\arraystretch}{0.94}'
    for index,row in enumerate(rows):
        if i==1 and index and index%4==0:tab.append(r'\addlinespace[1.5pt]')
        assert list(row)==keys
        md.append('| '+' | '.join(map(str,row.values()))+' |')
        tab.append(' & '.join(tex(v) for v in row.values())+r' \\')
    tab.extend([r'\bottomrule',r'\end{tabular}}',r'\caption{'+tex(caption)+'}',r'\label{tab:fa-'+slug.replace('_','-')+'}',r'\end{table*}'])
    dest.with_suffix('.md').write_text('\n'.join(md)+'\n')
    dest.with_suffix('.tex').write_text('\n'.join(tab)+'\n')


def quality(row):
    return dict(FEC=pp(row['FEC']),BEC=pp(row['BEC']),TG=f(row['TG']),EG=pp(row['EG']),
                BU=pp(row['budget_utilization']),**{'Comp.':pp(row['completeness'])},
                FR=f(row['FR']),FF=f(row['FF']),RD=f(row['RD']),**{'J-FG':f(row['J-FG'])})


def exploration():
    from phase15.selection import pair_scores,aggregate
    rows=[]
    def add(stage,name,split,budgets,r):
        data={k:float(r[k]) for k in ['FEC','BEC','EG','completeness','J','generated_tokens']}
        rows.append(dict(Phase=stage,Setting=name,**{'Train/val':split,'B':budgets,'FEC':pp(data['FEC']),
               'BEC':pp(data['BEC']),'EG':pp(data['EG']),'Comp.':pp(data['completeness']),
               'J':f(data['J'],4),'Gen.':f(data['generated_tokens'],1)}))
    for n in [0,2,5]:
        preds=score.read_jsonl(ROOT/f'results/soft_{n}.jsonl')
        val=aggregate(pair_scores(preds,read(ROOT/f'results/soft_{n}.scores.json')),preds)
        add('1',f'M3 KD epoch {n}','8/4 A','300',val)
    for row in readcsv(ROOT/'results_1_5/comparison.csv'):
        name={'E0':'E0 untrained','E1':'E1 M3','E2':'E2 weighted M3','E3':'E3 multi','E4':'E4 weighted multi'}[row['experiment']]
        add('1.5',name,'8/4 A','300',row)
    for row in readcsv(ROOT/'results_2/comparison.csv'):
        if row['method'] in ['H1','H2','H3']:
            add('2',{'H1':'H1 vanilla','H2':'H2 metrics','H3':'H3 feedback'}[row['method']],'8/4 A','300',row)
    for row in readcsv(ROOT/'results_2_5/comparison.csv'):
        n=row['method']
        if row['budget']=='macro' and n in ['H3-R','H4','H5','H6','E4']:
            add('2.5',n+' '+{'H3-R':'control','H4':'budget','H5':'multi-init','H6':'both','E4':'original'}[n],
                '8/8 B' if n=='E4' else '16/8 B','150,300',row)
    for row in readcsv(ROOT/'results_3/comparison.csv'):
        n=row['method']
        if row['budget']=='Macro' and n in ['C0','C0-R','C1','C2','C3','C4','C5']:
            add('3',n+' '+{'C0':'E4','C0-R':'matched','C1':'H5','C2':'direct','C3':'conditioned','C4':'routing','C5':'continuous'}[n],
                {'C0':'8/8 C','C2':'8+16/8 C','C4':'8 cal./8 C'}.get(n,'16/8 C'),'all',row)
    triple(6,'exploration','Internal experiments only. A, B and C are different training-split validation panels. B denotes evaluation budgets. Phase 1 J was recomputed using the later paired definition. Compare methods within panels only.',rows,4)


def scale():
    dev=read(D/'dev/complete.json')['results']
    new=[]
    for name in METHODS[4:]:
        m=dev[name]['macro']
        new.append(dict(Method=short(name),**{f'J {b}':f(dev[name]['budgets'][str(b)]['J'],4) for b in B},
                   **{'Macro J':f(m['J'],4),'FEC':pp(m['FEC']),'BEC':pp(m['BEC']),'EG':pp(m['EG']),
                      'Comp.':pp(m['completeness']),'Gen.':f(m['generated_tokens'],1)}))
    triple(5,'scale','Official Dev scale study. O denotes the original setting. C2 lists the soft setting first. The 32- and 56-article searches selected identical hard text. FEC, BEC and completeness are percentages. EG is in percentage points.',new)


def main():
    cfg=frozen()
    raw=read(T/'complete.json')['results']
    order=list(cfg['methods'])
    assert order==list(raw)
    records,pairs=export_metrics(T,raw)
    statistics(T,raw,pairs,[(x,y) for x in order for y in order])
    assert all(r['glider'] for r in records)
    primary=cfg['primary']
    test1=[]; test2=[]; test3=[]; efficiency=[]; checks=[]
    for n in order:
        calls=[]
        for b in B:
            row=next(r for r in records if r['method']==n and r['budget']==b)
            test1.append(dict(Method=short(n),B=b,**quality(row)))
            pred=score.read_jsonl(T/n/str(b)/'predictions.jsonl')
            report=read(T/n/str(b)/'official.json')
            for x,e in zip(pred,report['requests'],strict=True):
                g=x['generation_metadata']
                pl=x.get('planning_metadata',{})
                count=len(g['topics']) if 'topics' in g else (2 if pl else 1)
                calls.append(count)
                entry=dict(method=n,budget=b,article=x['doc_id'],request_id=x['request_id'],calls=count,
                    input_tokens=g['input_tokens']+pl.get('input_tokens',0),virtual_tokens=g.get('virtual_tokens',0),
                    summary_tokens=g['generated_tokens'],planning_tokens=pl.get('generated_tokens',0),
                    output_text_tokens=g['output_tokens'])
                entry['generated_tokens']=entry['summary_tokens']+entry['planning_tokens']
                entry['total_tokens']=entry['input_tokens']+entry['generated_tokens']
                efficiency.append(entry)
                for k,v in e['errors'].items():checks.append(dict(method=n,budget=b,id=x['request_id'],field=k,reason=v))
            for q in report['pairs']:
                for k,v in q['errors'].items():checks.append(dict(method=n,budget=b,id=q['pair_id'],field=k,reason=v))
        m=next(r for r in records if r['method']==n and r['budget']=='Macro')
        test2.append(dict(Method=short(n),**quality(m),**{'E-FAS':f(m['EFAS'],4),'J':f(m['J'],4)}))
        test3.append(dict(Method=short(n),Calls=f(mean(calls)),Input=f(m['input_tokens'],1),Virt=f(m['virtual_tokens'],0),
                  Summary=f(m['summary_tokens'],1),Plan=f(m['planning_tokens'],1),Generated=f(m['generated_tokens'],1),
                  Total=f(m['total_tokens'],1),**{'s/req':f(m['latency_s'],3),'GiB':f(m['peak_gib']),'Batch':m['batch_size'],
                  'Cut %':pp(m['truncation']),'Viol. %':pp(m['violation'])}))
    table(T/'tokens_by_request.csv',efficiency)
    save(T/'metric_errors.json',dict(count=len(checks),errors=checks))
    cap='FEC, BEC, BU and completeness are percentages. TG and EG are percentage-point gains. FR, FF and RD use a 1--5 scale. J-FG is a score difference.'
    triple(1,'main','Frozen Test results on 16 articles per budget. '+cap+' O denotes the original setting. The judge metrics use available observations.',test1)
    triple(2,'overall','Equal-budget Test averages. '+cap+' E-FAS and J use a unit scale. Judge scores average over valid observations within each budget. The Dev-selected primary method is '+short(primary)+'.',test2)
    triple(3,'efficiency','Test inference per request. Virtual positions are included in input. Planning includes reasoning once. Latency and peak memory use different hardware and batch sizes across historical and new runs. Cut is estimated truncation.',test3)
    selected=cfg['hybrid_components']+[cfg['winners']['hybrid']]
    roles=['Soft only','Hard only','Direct hybrid']
    for family,n in cfg['winners'].items():
        if n not in selected:selected.append(n);roles.append('Best '+family)
    if 'C2-Orig-Orig' not in selected:selected.append('C2-Orig-Orig');roles.append('Original')
    abl=[]
    for role,n in zip(roles,selected):
        m=raw[n]['macro']
        abl.append(dict(Role=role,Method=short(n),**{f'J {b}':f(raw[n]['budgets'][str(b)]['J'],4) for b in B},
                J=f(m['J'],4),FEC=pp(m['FEC']),BEC=pp(m['BEC']),EG=pp(m['EG']),
                **{'Comp.':pp(m['completeness']),'Gen.':f(m['generated_tokens'],1)}))
    triple(4,'ablation','Frozen Test ablation. The first two rows are the actual components of the third row. Any additional rows are separate comparisons. EG is in percentage points.',abl,2)
    scale()
    exploration()
    for file in ['articles.csv','leave_one_out.csv','contrasts.csv','stability.csv','eligibility.csv','tokens_by_request.csv','metric_errors.json','comparison.json','comparison.csv','pairs.csv']:
        shutil.copy2(T/file,A/'statistics'/('test_'+file))
    for file in ['articles.csv','leave_one_out.csv','contrasts.csv','stability.csv','eligibility.csv','comparison.json','comparison.csv','pairs.csv']:
        shutil.copy2(D/'dev'/file,A/'statistics'/('dev_'+file))
    for file in D.glob('*.csv'):shutil.copy2(file,A/'statistics'/file.name)
    print('Exported six tables. Primary',primary,'J',raw[primary]['macro']['J'])

if __name__=='__main__':main()
