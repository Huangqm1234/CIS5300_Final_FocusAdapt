import csv,json,hashlib,re
from pathlib import Path
from statistics import mean
from tokenizers import Tokenizer

P=Path(__file__).resolve().parents[1]
def j(p):return json.loads(p.read_text())
def stream(p):return map(json.loads,p.read_text().splitlines())
def norm(s):return ' '.join(s.split())

def run():
    split=j(P/'split.json')
    docs=split['groups']['confirm']
    assert len(set(sum(split['groups'].values(),[])))==56
    assert len(docs)==36
    cfg=j(P/'confirm.json')
    for f,h in cfg['files'].items():assert hashlib.sha256((P/f).read_bytes()).hexdigest()==h
    mode,=cfg['methods']
    tokenizer=Tokenizer.from_file(str(P.parent/'models/Qwen3-4B/tokenizer.json'))
    def count(s):return len(tokenizer.encode(s,add_special_tokens=False).ids)
    a={x['doc_id']:x for x in stream(P.parent.parent/'final_project_M3/data/train/articles.jsonl') if x['doc_id'] in docs}
    roots=P/'results/confirm'
    info=[]
    for b in split['budgets']:
        for start in range(0,len(docs),12):
            tail=Path(str(b))/str(start)/'predictions.jsonl'
            raw=stream(roots/'drafts'/tail)
            pred=stream(roots/mode/tail)
            control=stream(roots/'lead'/tail)
            for r,p,c in zip(raw,pred,control,strict=True):
                assert r['request_id']==p['request_id']==c['request_id']
                m=p['generation_metadata']
                assert m['generated_token_ids']==r['meta']['generated_token_ids']
                assert tokenizer.decode(m['generated_token_ids'],skip_special_tokens=True)==r['draft']
                assert count(p['generated_text'])==m['output_tokens']<=b
                assert 0<m['generated_tokens']==len(m['generated_token_ids'])<=int(.68*b)
                topics=[t for t in a[p['doc_id']]['topics'] if t['topic_id'] in p['required_topic_ids']]
                built=[]
                source=0
                qwen=0
                for t,sentences in zip(topics,p['trace'],strict=True):
                    for origin,idx,s in sentences:
                        assert norm(s) in norm(t['text'] if origin=='source' else r['draft']),(p['request_id'],s)
                        if origin=='source':source+=1
                        else:qwen+=1
                    built.append('### '+t['label']+'\n'+' '.join(s[2] for s in sentences))
                assert '\n\n'.join(built)==p['generated_text']
                f=p['required_topic_ids'].index(p['focus_topic_id'])
                info.append(dict(id=p['request_id'],b=b,qwen=qwen,source=source,displayed=m['output_tokens'],
                                 changed=p['generated_text']!=c['generated_text'],focus_changed=p['trace'][f]!=c['trace'][f],
                                 missing=sum(not t for t in p['trace']),bad_end=sum(bool(t and re.search(r'\b[A-Z]\.$',t[-1][2])) for t in p['trace'])))
    assert len(info)==len({row['id'] for row in info})==288
    with (P/'recount.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=info[0])
        w.writeheader()
        w.writerows(info)
    for b in split['budgets']+['macro']:
        group=[r for r in info if b=='macro' or r['b']==b]
        print(b,'requests',len(group),{k:sum(r[k] for r in group) for k in list(info[0])[2:]})
    tests=list(csv.DictReader((P/'comparison.csv').open()))
    gate={ref:dict(macro_lower_bound_positive=next(float(r['low'])>0 for r in tests if r['reference']==ref and r['budget']=='macro'),
                   four_budgets_ahead=all(float(r['delta'])>0 for r in tests if r['reference']==ref and r['budget']!='macro'))
          for ref in ['M3','Simple']}
    print(gate)
    if not all(gate['M3'].values()):raise SystemExit('M3 internal improvement gate failed')
if __name__=='__main__':run()
