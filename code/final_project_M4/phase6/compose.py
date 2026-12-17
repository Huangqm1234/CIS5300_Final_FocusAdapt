import re
from functools import lru_cache
from final_project_M3.src.strong_baseline import required_topics, sentence_complete
from final_project_M3.src.score import split_units
from final_project_M3.src.common import PREDICTION_FIELDS
from final_project_M3.src.token_budget import check_completion
from m4.core import save_rows,aligned
from phase25.generation import continuation
from phase25.common import score

def focus_prompt(a,r):
    label=next(t['label'] for t in a['topics'] if t['topic_id']==r['focus_topic_id'])
    source='\n\n'.join(f"### {t['label']}\n{t['text']}" for t in a['topics'])
    words=int((r['budget_tokens']-24)*.34)
    return [dict(role='system',content='You write the detailed focus paragraph of a multi-section explanation. '
                 'A separate formatter supplies all headings and brief background sections from the source.'),
            dict(role='user',content=f"Article: {a['title']}\n\n{source}\n\n{r['user_request']}\n\n"
                 f'Your part: write ONLY the body for "{label}", about {words} words. '
                 f'State the most important facts of the "{label}" section in several short, self-contained sentences. '
                 'Preserve the precise terms, names, quantities and relationships from that section. '
                 'Use a different key fact in each sentence. No heading, preamble or bullets.')]

def sentences(text):
    return [s for s in split_units(text) if sentence_complete(s) and len(s.split())>=4 and '###' not in s]

def vocab(text):
    return set(re.findall(r'[a-z0-9]{4,}',text.lower()))

def quality(i,s,title):

    weak=bool(re.match(r'(?i)^(it|this|that|these|those|they|such|however|he|she|for example|therefore)\b',s))
    return 1.0/(1+i*.27)+.22*bool(vocab(s)&title)-.55*weak+.008*min(22,len(s.split()))

def complete_units(text):

    text=re.sub(r'\b(?:[A-Z]|c|ca|approx|ed|vol|No|Jan|Feb|Mar|Apr|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec)\.(?=\s+[\w\d])',
                lambda m:m.group().replace('.','\ue001'),text)
    return [u.replace('\ue001','.') for u in sentences(text) if not re.search(r'\b[A-Z]\.$',u)]

def independent(text):
    return not re.search(r'^(?:it|this|that|these|those|they|their|such|however|he|she|its|his|her|for example|therefore|as a result)\b|\b(?:this problem|this issue|these hypotheses|this process|such a|these methods)\b',text,re.I)

def affinity(s,draft_units):
    a=vocab(s)
    def sim(j,u):
        c=vocab(u)
        return len(a & c)/max(1,(len(a)*len(c))**.5)/(1+.05*j)
    return max((sim(j,u) for j,u in enumerate(draft_units)),default=0)

def assemble(tok,a,r,draft,share,mode):
    improved=mode in ('aligned','prose','lead')
    units=complete_units if improved else sentences
    ts=required_topics(r,a)
    f=[t['topic_id'] for t in ts].index(r['focus_topic_id'])
    n,b=len(ts),r['budget_tokens']
    @lru_cache(None)
    def size(s):return len(tok.encode(s,add_special_tokens=False))
    def format_all(bodies):
        return '\n\n'.join('### '+t['label']+'\n'+v for t,v in zip(ts,bodies,strict=True))
    space=b-size(format_all(['']*n))-2
    source=[units(t['text']) for t in ts]
    title=vocab(a['title'])
    gen=units(draft)

    options=[]
    for i,ss in enumerate(source):
        opts=[(quality(j,s,title),j,s,'source') for j,s in enumerate(ss)]
        if improved:
            opts=[(q-(0 if independent(s) else 1.3),j,s,o) for q,j,s,o in opts]
        if i==f and mode=='aligned':

            opts=[(q+2.4*affinity(s,gen),j,s,o) for q,j,s,o in opts]
        elif i==f:
            opts+=[(3.0-j*.1,j,s,'qwen') for j,s in enumerate(gen)]
        options.append(sorted(opts,key=lambda o:-o[0]))
    bodies=['']*n
    trace=[[] for _ in ts]
    mins=[min([size(z[2]) for z in opts] or [0]) for opts in options]
    if improved:

        for i in range(n):
            valid=[size(s) for q,j,s,o in options[i] if independent(s)]
            if valid and sum(mins)-mins[i]+min(valid)<=space:
                mins[i]=min(valid)
    order=[f]+sorted((i for i in range(n) if i!=f),key=lambda i:-mins[i])
    def add(i,limit):
        for _,j,s,origin in options[i]:
            if improved and trace[i] and origin=='source' and not independent(s):continue
            words=vocab(s)
            if any(s==p or len(words&vocab(p))>.6*max(1,min(len(words),len(vocab(p)))) for _,_,p in trace[i]):
                continue
            tentative=trace[i]+[(origin,j,s)]
            if improved:
                tentative.sort(key=lambda item:(item[0]!='qwen',item[1]))
            value=' '.join(z[2] for z in tentative)
            if size(value)>limit:continue
            updated=bodies.copy()
            updated[i]=value
            if size(format_all(updated))<=b:
                bodies[i]=value
                trace[i]=tentative
                return True
        return False
    for ix,i in enumerate(order):
        spare=space-sum(map(size,bodies))-sum(mins[j] for j in order[ix+1:])
        target=int(space*share) if i==f else spare//(n-ix)+sum(mins[j] for j in order[ix+1:])//(n-ix)
        cap=min(spare,max(target,mins[i]))
        if not add(i,cap):add(i,spare)
        if i==f:
            while add(i,cap):pass

    while True:
        priority=sorted(range(n),key=lambda i:size(bodies[i])/(share if i==f else (1-share)/(n-1)))
        if not any(add(i,b-size(format_all(bodies))+size(bodies[i])) for i in priority):break
    text=format_all(bodies)
    return text,trace

def compose(run,rows,mode,folder):
    assert mode in ('focus','balanced','extract','aligned','prose','lead')
    path=folder.parent.parent.parent/'drafts'/folder.parent.name/folder.name/'predictions.jsonl'
    path.parent.mkdir(parents=True,exist_ok=True)
    if mode not in ('extract','lead') and not path.exists():
        dialogs=[focus_prompt(run.articles[r['doc_id']],r) for r in rows]
        drafts=continuation(run,dialogs,int(rows[0]['budget_tokens']*.68),'focus')
        save_rows(path,[dict({k:r[k] for k in PREDICTION_FIELDS},draft=text,meta=m) for r,(text,m) in zip(rows,drafts,strict=True)])
    empty=dict(draft='',meta=dict(input_tokens=0,generated_tokens=0,finish_reason='none'))
    inputs=[empty]*len(rows) if mode in ('extract','lead') else aligned(score.read_jsonl(path),rows)
    out=[]
    for r,p in zip(rows,inputs,strict=True):
        text,trace=assemble(run.tok,run.articles[r['doc_id']],r,p['draft'],.4 if mode=='balanced' else .58,mode)
        meta=dict(**p['meta'],generation_calls=int(mode not in ('extract','lead')),
                  output_tokens=check_completion(run.tok,text,r['budget_tokens'],[],r['request_id']))
        out.append(dict({k:r[k] for k in PREDICTION_FIELDS},method=mode,generated_text=text,
                        generation_metadata=meta,trace=trace))
    return out
