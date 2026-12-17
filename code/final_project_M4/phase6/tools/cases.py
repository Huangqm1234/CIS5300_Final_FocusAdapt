from phase6.summary import read,P,B,S,write
import csv,json
from statistics import mean
import re

def main():
    mode,=read(P/'confirm.json')['methods']
    docs=S['groups']['confirm']
    metrics={(r['method'],r['doc'],int(r['budget'])):r for r in csv.DictReader((P/'confirm_pairs.csv').open())}
    articles={r['doc_id']:r for r in map(json.loads,(P.parent.parent/'final_project_M3/data/train/articles.jsonl').read_text().splitlines()) if r['doc_id'] in docs}
    by_doc=[]
    for d in docs:
        r=dict(doc=d,title=articles[d]['title'])
        for name in [mode,'M3','Simple','lead']:
            r[name]=mean(float(metrics[name,d,b]['J']) for b in B)
        for ref in ['M3','Simple','lead']:
            r['vs_'+ref]=r[mode]-r[ref]
        by_doc.append(r)
    by_doc.sort(key=lambda x:x['vs_M3'])
    write('article_deltas.csv',by_doc)
    print('largest loss and gain',by_doc[0],by_doc[-1])
    out=[]
    for ref in ['M3','lead']:
        for key,fn in [('lowest_delta',min),('highest_delta',max)]:
            row=fn(by_doc,key=lambda r:r['vs_'+ref])
            d=row['doc']
            def diff(b):return float(metrics[mode,d,b]['J'])-float(metrics[ref,d,b]['J'])
            b=fn(B,key=diff)
            block=str(12*(docs.index(d)//12))
            path=P/'results/confirm'
            def sample(name):
                folder=P.parent/'phase4/results/teachers/M3'/str(b) if name=='M3' else path/name/str(b)/block
                lines=(folder/'predictions.jsonl').read_text().splitlines()
                return {p['request_id']:p['generated_text'] for p in map(json.loads,lines) if p['doc_id']==d}
            examples={name:dict(metrics=metrics[name,d,b],pair=sample(name)) for name in [mode,ref]}
            out.append(dict(ref=ref,case=key,article=row,budget=b,delta=diff(b),examples=examples))
            print(ref,key,d,b,round(diff(b),4),[[round(float(r['metrics'][k]),4) for k in ['J','FEC','BEC','EG','completeness']] for r in examples.values()])
    (P/'cases.json').write_text(json.dumps(out,ensure_ascii=False,indent=2)+'\n')

if __name__=='__main__':main()
