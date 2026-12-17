import argparse, re, json
from collections import Counter
from phase7.judge_export import OUT, P, B, METHODS, METRICS, records, write, read, val, sha

def diagnostics(split):
    root=P/'judging'/split
    ratings={}
    for method in ['aligned','lead']:
        for b in B:
            report=read(root/method/str(b)/'official.json')
            for row in report['requests']:
                j=row['judge']
                for key,items in [('FR',j['focus_relevance'].values()),('FF',[j['FF']]),('RD',[j['RD']]),
                                  ('topic',[r for line in row['semantic']['ratings'] for r in line])]:
                    for item in items:
                        h=item['prompt_sha256']
                        record=(key,item.get('output_tokens'),item['score'],item.get('raw_output',''))
                        if h in ratings:assert ratings[h]==record
                        ratings[h]=record
    counts=[]
    for key in ['topic','FR','FF','RD']:
        rows=[r for r in ratings.values() if r[0]==key]
        bad=[r for r in rows if r[2] is None]
        multi=sum(len(re.findall(r'<score>\s*[1-5]\s*</score>',r[3],re.I))>1 for r in bad)
        counts.append(dict(criterion=key,unique_inputs=len(rows),valid=len(rows)-len(bad),missing=len(bad),
                           multiple_integer_tags=multi,other_missing=len(bad)-multi,missing_at_output_cap=sum(r[1]==1024 for r in bad)))
    log=root/'logs'
    summary=read(log/'time.json')
    batches=[json.loads(line) for p in sorted((log/'ratings').glob('batch*.jsonl')) for line in p.read_text().splitlines()]
    assert all(r['prompt_sha256'] in ratings for r in batches)
    assert len(set(r['prompt_sha256'] for r in batches))==len(batches)
    assert summary['unique']==len(ratings)
    manifest=read(log/'manifest.json')
    for path,h in manifest['hashes'].items():
        src=(P.parent.parent if path.startswith('final_project_') else P.parent)/path
        assert sha(src)==h
    stats=dict(split=split,config=summary['config'],requests=summary['requests'],unique=summary['unique'],
               new_ratings=len(batches),new_input_tokens=sum(r['input_tokens'] for r in batches),
               new_output_tokens=sum(r['output_tokens'] for r in batches),time_log=summary['seconds'],
               queues=[read(p) for p in sorted(log.glob('queue_*.json'))],
               probe=[read(p) for p in sorted((log/'ratings').glob('probe_stream*.json'))],
               hashes=manifest['hashes'],reports={str(p.relative_to(root)):sha(p) for p in sorted(root.glob('*/*/official.json'))})
    write(OUT/f'{split}_parse.csv',counts)
    (OUT/f'{split}_audit.json').write_text(json.dumps(stats,indent=2)+'\n')
    print(split,counts)

names=dict(Simple='Simple',Strong_V1='Strong V1',Strong_V2='Strong V2',M3='M3',
           lead='Extraction only',aligned='Qwen-guided',**{'C2-56-Orig':'Original M4'})
def fmt(v):return 'NA' if val(v) is None else f'{float(v):.2f}'
def tables(splits):
    tex=['% Requires booktabs. Each cell reports score (number valid).',
         r'\begin{table*}[t]',r'\centering\small',r'\begin{tabular}{llrrrrr}',r'\toprule',
         r'Split & Method & FR & FF & RD & TG (pp) & J-FG \\',r'\midrule']
    for split in splits:
        mm=[r for r in records(OUT/f'{split}_comparison.csv') if r['budget']=='Macro']
        assert [r['method'] for r in mm]==METHODS
        md=[f'## {split.title()}','','|方法|FR|FF|RD|TG (pp)|J-FG|','|---|---:|---:|---:|---:|---:|']
        for r in mm:
            def cell(k,total=False):
                n=r[k+'_valid']+('/'+r[k+'_total'] if total else '')
                suffix='' if r[k+'_budgets']=='4' else '*'
                return f"{fmt(r[k])}{suffix} ({n})"
            name=names[r['method']]
            md.append('|'+'|'.join([name]+[cell(k,True) for k in METRICS])+'|')
            tex.append(' & '.join([split.title(),name]+[cell(k) for k in METRICS])+r' \\')
        (OUT/f'{split}_table.md').write_text('\n'.join(md)+'\n')
        if split!=splits[-1]:tex.append(r'\midrule')
    tex+=[r'\bottomrule',r'\end{tabular}',r'\caption{GLIDER on previously evaluated splits. Each cell gives the mean over eligible budgets and the total valid count. FR, FF and RD have 64 Dev / 128 Test requests. TG and J-FG have 32 Dev / 64 Test pairs. An asterisk indicates fewer than four eligible budgets. Missingness varies by method.}',r'\label{tab:glider-followup}',r'\end{table*}']
    (OUT/'tables.tex').write_text('\n'.join(tex)+'\n')
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--raw',action='store_true')
    ap.add_argument('--split',choices=['dev','test','both'],default='both')
    args=ap.parse_args()
    splits=['dev','test'] if args.split=='both' else [args.split]
    if args.raw:
        for s in splits:diagnostics(s)
    tables(splits)
