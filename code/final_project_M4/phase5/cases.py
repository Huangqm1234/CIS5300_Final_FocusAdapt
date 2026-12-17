import re
from .common import *
from .tables import short,readcsv

def pick_passage(source,claims):
    units=re.split(r'(?<=[.!?])\s+',source)
    terms=lambda t:set(re.findall(r'[a-z0-9]{4,}',t.lower()))
    features=terms(' '.join(claims))
    best=max(units,key=lambda u:len(features&terms(u)))
    return best.strip()


def main():
    cfg=frozen()
    articles,requests=official_data()
    m=cfg['primary']
    h=cfg['winners']['hybrid']
    s,q=cfg['hybrid_components']
    out=A/'case_studies'
    pairs=readcsv(T/'pairs.csv')
    by={(r['method'],r['pair_id']):r for r in pairs}
    ids=[r['pair_id'] for r in pairs if r['method']==m]
    get=lambda n,p,k='J':float(by[n,p][k])
    lookup={r['request_id']:r for r in requests}
    runs={}
    for n in dict.fromkeys([m,'M3',h,s,q]):
        for b in B:
            f=T/n/str(b)
            pred=score.read_jsonl(f/'predictions.jsonl')
            official=read(f/'official.json')
            details=read(f/'result.json')['details']
            for i in range(0,len(pred),2):
                p=pred[i]['pair_id']
                runs[n,p]=dict(metrics=by[n,p],official=next(x for x in official['pairs'] if x['pair_id']==p),
                    outputs=list(zip(pred[i:i+2],official['requests'][i:i+2],details[i:i+2],strict=True)))
    gap=lambda p:get(m,p)-get('M3',p)
    synergy=lambda p:get(h,p)-max(get(s,p),get(q,p))
    def cut(p):
        return any(d['truncated'] for x,e,d in runs[m,p]['outputs'])
    tight=[p for p in ids if int(by[m,p]['budget'])==150 and cut(p)]
    cases=[('01_m4_gain','主方法优势',max(ids,key=gap),[m,'M3']),
           ('02_m3_gain','M3 优势',min(ids,key=gap),[m,'M3']),
           ('03_swap_success','焦点切换成功',max(ids,key=lambda p:get(m,p,'EG')),[m,'M3']),
           ('04_swap_failure','焦点切换失败',min(ids,key=lambda p:get(m,p,'EG')),[m,'M3']),
           ('05_short','短预算截断',min(tight,key=lambda p:get(m,p)) if tight else None,[m,'M3']),
           ('06_hybrid','直接组合超过两个组件',max(ids,key=synergy) if max(map(synergy,ids))>0 else None,[s,q,h])]
    index=['# Test 案例索引','','以预先冻结的主方法和严格配对的组件构造案例。采用 J 差值、EG 的极值，以及 B=150 发生疑似截断的最低 J 对。这些是诊断样本，不代表总体发生率。各节引用片段按与关键事实的词汇重合选取，完整原始文本见归档。','']
    records=[]
    for filename,title,pid,ns in cases:
        if not pid:
            index.append(f'- {title}未发现符合定义的样本。')
            continue
        doc=by[m,pid]['doc']
        b=int(by[m,pid]['budget'])
        a=articles[doc]
        top={t['topic_id']:t for t in a['topics']}
        index.append(f"- [{title} · {a['title']} · B={b}]({filename}.md)")
        lines=[f"# {title} · {a['title']}",'',f"文章 {doc}，配对 {pid}，预算 {b}。", '',
               '## 原文与请求','']
        for x,ev,d in runs[m,pid]['outputs']:
            r=lookup[x['request_id']]
            lines.extend([f"**{top[x['focus_topic_id']]['label']}** · {r['request_id']}",'',r['user_request'],''])
        facts=runs[m,pid]['outputs'][0][1]['facts']
        for k,t in top.items():
            claims=[x['claim'] for x in facts if x['topic_id']==k and x['is_essential']]
            lines.extend([f"### {t['label']}",'',pick_passage(t['text'],claims),''])
        for n in ns:
            rec=runs[n,pid]
            row=rec['metrics']
            lines.extend([f'## {short(n)}','',
                 f"J {get(n,pid):.4f}，EG {get(n,pid,'EG')*100:+.2f} pp，FEC {get(n,pid,'FEC'):.2%}，BEC {get(n,pid,'BEC'):.2%}，结构通过 {get(n,pid,'completeness'):.2%}。",
                 '', '官方配对指标 '+json.dumps(rec['official']['metrics'],ensure_ascii=False),''])
            for x,e,d in rec['outputs']:
                g=x['generation_metadata']
                z=x.get('planning_metadata',{})
                inpt=g['input_tokens']+z.get('input_tokens',0)
                gen=g['generated_tokens']+z.get('generated_tokens',0)
                lines.extend([f"### 焦点 {top[x['focus_topic_id']]['label']}",'',
                     f"输入 {inpt}，摘要生成 {g['generated_tokens']}，规划 {z.get('generated_tokens',0)}，总推理 {inpt+gen}，最终输出 {e['output_tokens']}。",
                     f"各节正文 Token {d['body_tokens']}，停止原因 {g['finish_reason']}，疑似截断 {d['truncated']}。",'',
                     '官方请求指标 '+json.dumps(e['metrics'],ensure_ascii=False),'',
                     '~~~text',x['generated_text'],'~~~',''])
                for flag in [True,False]:
                    lines.append('**NLI 判定覆盖的关键事实**' if flag else '**NLI 判定遗漏的关键事实**')
                    lines.append('')
                    entries=[r for r in e['facts'] if r['is_essential'] and r['covered']==flag]
                    if not entries:lines.append('- 无')
                    for fact in entries:
                        lines.append(f"- {top[fact['topic_id']]['label']} · {fact['fact_id']} · {fact['max_entailment']:.3f} · {fact['claim']}")
                    lines.append('')
            records.append(dict(category=filename,doc=doc,title=a['title'],pair_id=pid,budget=b,method=n,
                J=get(n,pid),EG=get(n,pid,'EG'),FEC=get(n,pid,'FEC'),BEC=get(n,pid,'BEC'),
                completeness=get(n,pid,'completeness'),body_tokens=[d['body_tokens'] for x,e,d in rec['outputs']]))
        lines.extend(['## 诊断',''])
        if filename=='05_short':
            lines.append('至少一条回答因长度上限停止并出现不完整迹象。对照上方正文占用、末节和缺失事实，可定位预算耗尽的位置。单看 cap 不能判断句子是否完整。')
        elif 'swap' in filename:
            for x,e,d in runs[m,pid]['outputs']:
                k=e['focus_topic_id']
                other=next(v for w,v,s0 in runs[m,pid]['outputs'] if v['focus_topic_id']!=k)
                lines.append(f"- {top[k]['label']} 成为焦点时关键覆盖为 {e['essential_coverage_by_topic'][k]:.1f}%，作背景时为 {other['essential_coverage_by_topic'][k]:.1f}%。")
            lines.append('这两个方向的百分点差取均值即 EG。应结合事实清单区分主动强调与其他章节被截断造成的差异。')
        else:
            x,y=(h,max([s,q],key=lambda n:get(n,pid))) if filename=='06_hybrid' else (m,'M3')
            terms=[w*(get(x,pid,k)-get(y,pid,k)) for k,w in [('EFAS',.5),('EG',.3),('completeness',.2)]]
            lines.append(f"{short(x)} 减 {short(y)} 的 J 差为 {sum(terms):+.4f}。E-FAS、EG 和结构项分别贡献 {terms[0]:+.4f}、{terms[1]:+.4f}、{terms[2]:+.4f}。这是分数分解，无法直接证明模型内部的因果机制。")
        reading={
            'wiki_23634_b300_p1':'两种方法都满足结构检查。历史与词源成为焦点时，NLI 给组合的两条历史事实均判覆盖，给 M3 判零。分类一节在两条组合摘要中分别占 21、53 个正文 Token，相应覆盖从 0 到 50%。第二条组合回答仍在末节截断。第一条中 Berzelius 命名的信息还重复了一次，高 J 并不保证无冗余。',
            'wiki_736_b150_p1':'要求突出奖项时，组合把前 77 和 61 个正文 Token 用在生平和科研经历，未出现末尾的奖项一节。M3 分给奖项 38 个正文 Token，覆盖该节一半的关键事实。M3 这一条使用了大量省略号，结构通过仍不能保证可读性。换成生平焦点时 M3 也没有完成全文。',
            'wiki_28431_b250_p1':'切换到探索目标时，第二节从 38 个正文 Token 增至 88 个，覆盖从 0 升至 100%。另一方向的未来探索一节覆盖均为 50%。两条回答都没有完成全文，配对 EG 的正值只反映一个方向的成功。',
            'wiki_18842359_b150_p1':'术语成为焦点时该节用了 87 个正文 Token，作背景时仅用 30 个，NLI 给出的关键覆盖却从 100% 降到 0。两条都有相近的开头。可检查该主题的事实措辞及 NLI 阈值，无法仅从分数认定较长文本完全没有信息。',
            'wiki_42888_b150_p1':'要求突出第五节时，前三节用掉 45、53、31 个正文 Token，后两节未出现。改为突出第一节又把 107 个正文 Token 用在第一节，第二节未写完。两条都达到 147 个生成位置。此例说明局部扩写可能挤占后续主题，EG 为负也会让 J 低于零。',
            'wiki_8501_b300_p1':'组合两次都通过结构检查。历史一节从背景的 34 个正文 Token 增到焦点的 66 个，关键覆盖从 0 到 100%。它成为焦点时，两个单独组件的历史覆盖均为 0。该对展示了一次互补现象，不能推断所有文章均有该效果。'}
        if pid in reading:lines.extend(['','### 样本解读','',reading[pid]])
        (out/(filename+'.md')).write_text('\n'.join(lines)+'\n')
    table(out/'cases.csv',records)
    (out/'README.md').write_text('\n'.join(index)+'\n')

if __name__=='__main__':main()
