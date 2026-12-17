import csv
from statistics import mean
from .common import OUT, B, ARMS, read, save


def rows(name):
    with (OUT/name).open() as f:
        return list(csv.DictReader(f))


def comparison():
    data=rows('comparison.csv')
    lines=[]
    for b in ['150','300','macro']:
        lines.extend(['### '+('双预算宏平均' if b=='macro' else '预算 '+b),'',
          '|方法|J|E-FAS|FEC %|BEC %|EG pp|结构 %|BU %|触顶 %|截断 %|章节增益 pp|均输入|均生成|均总量|',
          '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|'])
        for r in data:
            if r['budget']!=b or r['method']=='E0-ID':
                continue
            def fmt(k,scale=1,n=4):
                return f"{scale*float(r[k]):.{n}f}" if r[k] else '—'
            line=[r['method'],fmt('J'),fmt('EFAS')]
            line.extend(fmt(k,100,2) for k in ('FEC','BEC','EG','completeness','budget_utilization',
                                            'length_limit','truncation','section_gain'))
            line.extend(fmt(k,1,2) for k in ('input_tokens','generated_tokens','total_tokens'))
            lines.append('|'+'|'.join(line)+'|')
        lines.append('')
    return '\n'.join(lines)


def trajectory():
    data=rows('convergence.csv')
    selected=rows('selected.csv')
    cands=rows('candidates.csv')
    lines=['|方法|起点|第 1 轮|第 2 轮|第 3 轮|第 4 轮|第 5 轮|新指令最高 J|新指令均值|',
           '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for arm in ARMS:
        vals=[float(x['J']) for x in cands if x['arm']==arm and x['budget']=='macro']
        line=[arm,*[f"{float(x['raw_J']):.4f}" for x in data if x['arm']==arm],f'{max(vals):.4f}',f'{mean(vals):.4f}']
        lines.append('|'+'|'.join(line)+'|')
    prompts=['# 训练集锁定的通用写作指令','',
      '固定上下文由 [Phase 2 的 messages 函数](../phase2/prompts.py) 构造。以下指令直接填入 Writing strategy 字段，不能脱离固定上下文比较。','']
    for row in selected:
        arm=row['arm']
        prompts.extend([f"## {arm}",'',f"训练 J 为 {float(row['training_J']):.5f}，排序目标为 {float(row['objective']):.5f}，"
                        f"指令长度为 {row['instruction_tokens']} tokens。[文本]({arm}/best.txt) · "
                        f"[原始分数](train/{row['id']}/record.json)",'','~~~text',row['prompt'],'~~~',''])
    (OUT/'best_prompts.md').write_text('\n'.join(prompts))
    return '\n'.join(lines)


def costs():
    lines=['|方法|起点数|采样数|无效数|无效率|起点总量|优化器输入|优化器生成|候选输入|候选生成|合计|',
           '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for r in rows('offline_cost.csv'):
        line=[r['arm'],r['seed_count'],r['attempts'],r['invalid'],f"{float(r['invalid_rate']):.1%}",
              f"{int(r['seed_input'])+int(r['seed_output']):,}"]
        line.extend(f"{int(r[k]):,}" for k in ('optimizer_input','optimizer_output','evaluation_input','evaluation_output','total_tokens'))
        lines.append('|'+'|'.join(line)+'|')
    return '\n'.join(lines)


def ablation():
    data=rows('ablation.csv')
    names=['预算反馈 · 双手工起点','预算反馈 · 多起点','多起点 · 原诊断','多起点 · 预算诊断','预算反馈主效应','多起点主效应','交互项']
    lines=['|比较|150 ΔJ|300 ΔJ|宏 ΔJ|宏 ΔFEC pp|宏 ΔBEC pp|宏 ΔEG pp|宏 Δ结构 pp|宏 Δ截断 pp|',
           '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for i,name in enumerate(names):
        delta=[next(x for j,x in enumerate(t for t in data if t['budget']==b) if j==i) for b in ['150','300','macro']]
        line=[name,*[f"{float(x['J']):+.4f}" for x in delta]]
        line.extend(f"{float(delta[-1][k])*100:+.2f}" for k in ('FEC','BEC','EG','completeness','truncation'))
        lines.append('|'+'|'.join(line)+'|')
    return '\n'.join(lines)


def sensitivity():
    data=rows('validation_pairs.csv')
    titles=sorted({v['title'] for v in data})
    output=[]
    for b in ['150','300','macro']:
        def values(name):
            return [mean(float(v['J']) for v in data if v['title']==t and v['method']==name
                         and (b=='macro' or v['budget']==b)) for t in titles]
        for name in ['H5','H6','E4']:
            for ref in ['M3','E0','E4','Simple','Strong V1','Strong V2','H3']:
                if name==ref:
                    continue
                d=[x-y for x,y in zip(values(name),values(ref),strict=True)]
                loo=[mean(d[:i]+d[i+1:]) for i in range(len(d))]
                output.append(dict(budget=b,method=name,reference=ref,mean_delta=mean(d),
                    wins=sum(v>1e-10 for v in d),losses=sum(v< -1e-10 for v in d),
                    loo_min=min(loo),loo_max=max(loo),**dict(zip(titles,d))))
    with (OUT/'sensitivity.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(output[0]))
        writer.writeheader()
        writer.writerows(output)


def cases():
    pairs=rows('validation_pairs.csv')
    cases=rows('validation_cases.csv')
    overview=['# H6 双预算验证案例','',
              '每个预算按 H6 配对 J 选择最高、最低各一篇，平分按文章 ID 顺序。保留两条请求原文，包含实际截断位置。','']
    for b in ('150','300'):
        group=[x for x in pairs if x['budget']==b and x['method']=='H6']
        for label,fn in [('最高',max),('最低',min)]:
            r=fn(group,key=lambda v:float(v['J']))
            name=r['title']
            subset=[x for x in cases if x['method']=='H6' and x['budget']==b and x['title']==name]
            overview.extend([f"## B={b} · {label}分 · {name}",'',
                            f"配对 J 为 {float(r['J']):.4f}，EG 为 {float(r['EG']):+.4f}。",''])
            for x in subset:
                state='估计截断' if x['truncated']=='True' else '未判截断'
                overview.extend([f"### 焦点在第 {x['position']} 节",'',f"正文各节 tokens 为 {x['body_tokens']}，"
                                 f"FEC 为 {float(x['FEC']):.3f}，BEC 为 {float(x['BEC']):.3f}，{state}。",'',
                                 '~~~text',x['text'],'~~~',''])
    (OUT/'cases.md').write_text('\n'.join(overview))


if __name__=='__main__':
    cases()
    sensitivity()
    save(OUT/'tables.json',dict(comparison=comparison(),trajectory=trajectory(),costs=costs(),ablation=ablation()))
