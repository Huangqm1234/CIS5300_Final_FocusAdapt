from .common import *
from .tables import readcsv,short,f


def main():
    cfg=frozen()
    assert cfg['primary']=='C2-56-Orig' and read(T/'audit.json')['passed']
    raw=read(T/'complete.json')['results']
    assert abs(raw[cfg['primary']]['macro']['J']-.22083062939442877)<1e-12
    jrows=[]
    for n,x in raw.items():
        m=x['macro']
        jrows.append('|'+short(n)+'|'+'|'.join(f(v['J'],4) for v in x['budgets'].values())+
                     f"|{m['J']:.4f}|{m['generated_tokens']:,.1f}|{m['total_tokens']:,.1f}|")
    crows=[]
    for x in readcsv(T/'contrasts.csv'):
        if x['method']!=cfg['primary'] or x['budget']!='Macro':continue
        num=lambda k:f'{float(x[k]):+.4f}'
        crows.append(f"|{short(x['reference'])}|{num('delta_J')}|[{num('ci_low')}, {num('ci_high')}]|"+
                f"{x['win']}/{x['tie']}/{x['loss']}|[{num('loo_min')}, {num('loo_max')}]|")
    gl=['## GLIDER 正式评审','','下表为四档有效预算的等权均值，括号内是合计有效数。TG 和 J-FG 来自 64 对，FR、FF、RD 来自 128 条请求。不同方法和指标的有效子集不同。','',
        '|方法|TG (pp)|FR|FF|RD|J-FG|','|---|---:|---:|---:|---:|---:|']
    keys=['TG','FR','FF','RD','J-FG']
    macro={r['method']:r for r in read(T/'comparison.json')['records'] if r['budget']=='Macro'}
    a,b=macro[cfg['primary']],macro['M3']
    for n,z in macro.items():
        gl.append('|'+short(n)+'|'+'|'.join(f(z[k])+' ('+str(z[k+'_valid'])+')' for k in keys)+'|')
    cost=readcsv(A/'statistics/judge_cost.csv')[-1]
    gl+=['',f"Test 共有 {int(cost['logical_calls']):,} 次逻辑评审调用。新解码 {int(cost['decodes']):,} 次，其中 {int(cost['unparsed']):,} 次没有得到可解析的合法评分。这里按实际新增调用统计，表中有效数还受复用、多个评分联合要求以及整对缺失的影响。",
        '', 'TG 要求两条摘要的句子与主题矩阵可用。J-FG 使用跨焦点的四个评分，缺一即无法计算。未解析结果保留 null，无有效值的预算不填零。两份原始数据的缺失情况可从 [资格表](statistics/test_eligibility.csv)、[错误明细](statistics/test_metric_errors.json) 和 [评分诊断](statistics/test_judge_diagnostics.csv) 核对。主指标 J 不使用 GLIDER。']
    en=(f"The hybrid's mean GLIDER faithfulness rating is {f(a['FF'])} on {a['FF_valid']} valid requests, compared with {f(b['FF'])} on {b['FF_valid']} for M3. "
        f"Only {a['TG_valid']} of 64 hybrid pairs and {b['TG_valid']} M3 pairs have valid topic gain. We interpret the judge metrics cautiously.")
    text=(F/'results_body.md').read_text().replace('@JROWS@','\n'.join(jrows)).replace('@CROWS@','\n'.join(crows)).replace('@JUDGE@','\n'.join(gl))
    (A/'FINAL_RESULTS.md').write_text(text)
    (A/'FINAL_REPORT_NOTES.tex').write_text((F/'notes_body.tex').read_text().replace('@JUDGE@',en))
    print('Result sections exported',cost)

if __name__=='__main__':main()
