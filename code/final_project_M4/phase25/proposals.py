import re
from statistics import mean
from phase2.prompts import METRICS, invalid, normalized
from .common import *

TASK="""Improve a reusable English writing strategy for a source-grounded explanation. The writer covers all four or five topics in source order, giving extra detail on the user's chosen focus. It must work at BOTH 150 and 300 tokens including the fixed headings. Only content selection and compression can change. Keep the source, task, format, order, total limit and user request fixed. Infer weaknesses from the real training errors below. History lists top strategies by increasing objective. Higher is better. Case numbers are local, not content. Use no article-specific details."""
BUDGET="""Additional diagnostics by budget: generated = actual mean tokens, limit = fraction hitting the decoding cap, cut = estimated truncation fraction, unfinished = incomplete sentence endings, omitted = missing sections, repeat = duplicate phrases. Body allocations show actual tokens per section in source order excluding headings for a problem example, with the focus position counted from one. Explore how to use space across topics and finish with relevant facts without repetition. The objective averages J minus 0.1 times cut over both budgets."""
FORMAT="""Return one distinct, concrete instruction to the writer. Write two short sentences in everyday English, entirely in lowercase. Start with a verb. No preamble, commentary, numbers, abbreviations, metrics, labels, formatting commands, names or examples. Give only content and editing advice, roughly 25 to 55 words. Do not repeat a previous answer."""


def objective(arm,item):
    return item['metrics']['J_budget' if ARMS[arm][1] else 'J']


def rank(arm,history):
    return sorted(history,key=lambda x:-objective(arm,x))


def diagnostic(item,b):
    data=read(folder(item['prompt'])/str(b)/'result.json')
    m=data['metrics']
    sample=max(data['details'],key=lambda x:(x['truncated'],len(x['missing']),x['unfinished'],x['redundant']))
    return dict(generated=round(m['generated_tokens'],2),use=round(m['budget_utilization'],3),
                limit=m['length_limit'],cut=m['truncation'],unfinished=m['unfinished'],
                omitted=m['omission'],repeat=m['redundancy'],
                case={k:sample[k] for k in ('position','body_tokens','cap','truncated','unfinished','missing','redundant')})


def meta(arm,history):
    budget=ARMS[arm][1]
    info=[TASK,METRICS]
    if budget:
        info.append(BUDGET)
    for item in reversed(rank(arm,history)[:C['top_k']]):
        m=item['metrics']
        row=dict(strategy=item['prompt'],objective=round(objective(arm,item),6),
                 **{k:round(m[k],4) for k in ('J','FEC','BEC','EG','completeness','budget_utilization')})
        row['training_errors']={str(b):read(folder(item['prompt'])/str(b)/'result.json')['errors'] for b in B}
        if budget:
            row['budget_diagnostics']={str(b):diagnostic(item,b) for b in B}
        info.append(json.dumps(row,ensure_ascii=False,separators=(',',':')))
    info.append(FORMAT)
    return [dict(role='user',content='\n\n'.join(info))]


def reason(text,length,seen,titles,finished):
    if not finished:
        return 'truncated'
    if length>C['max_instruction_tokens']:
        return 'length'
    problem=invalid(text,length,seen,titles)
    if problem:
        return problem
    if re.search(r'(?i)\d|\b(fec|bec|efas|eg|tg|nli|glider|objective|token[s]?|budget|markdown|format|prompt|case|metric[s]?|json|label[s]?)\b|\n',text):
        return 'fixed field or diagnostic'
    if not re.match('[a-zA-Z]',text):
        return 'not plain prose'
    return None
