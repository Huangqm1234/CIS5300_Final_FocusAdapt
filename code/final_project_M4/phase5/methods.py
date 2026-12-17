from final_project_M3.src import strong_v1,strong_v2
from phase2.prompts import SYSTEM,END
from .tables import short,tex
from .common import *


def append_prompts(cfg):
    import re
    path=A/'raw_results/prompts'
    path.mkdir(parents=True,exist_ok=True)
    sections=[r'\section{Prompts and trainable parameters}',
        'We preserve the actual task instructions below. Braced fields are filled at run time. Explicit line breaks in long lines are for typesetting. The archive contains the original strings and the complete optimizer conversations.']
    def item(name,body):
        (path/(name.lower().replace(' ','_')+'.txt')).write_text(body)
        sections.extend([r'\subsection{'+tex(name)+'}',r'\begingroup\small\raggedright\ttfamily'])
        for line in body.splitlines():
            if line.strip():
                sections.append(tex(line).replace('{',r'\{').replace('}',r'\}').replace('_',r'_\allowbreak{}')+r'\par')
            else:sections.append(r'\smallskip')
        sections.append(r'\endgroup')
    for s,module in [('Strong V1',strong_v1),('Strong V2',strong_v2)]:
        item(s,'System\n'+module.SYSTEM_PROMPT+'\n\nUser\n'+module.USER_TEMPLATE)
    pre="""Article: {title}

Full original source:
{source_with_headings}

Required headings (in source order):
{headings}

User's focus: {focus_label}
Explain {title} using only the source. Cover every required topic, emphasize the focus, and use at most {budget} Qwen tokens including headings."""
    for stage in ['planning','generation']:
        system='Select source evidence and plan an explanation.' if stage=='planning' else 'Write a concise, complete explanation.'
        item('M3 '+stage,'System\n'+system+' Use only the supplied source.\n\nUser\n'+pre+
            ('' if stage=='planning' else '\n\nEditorial plan:\n{plan}')+'\n\n'+(M3/'prompts'/(stage+'.txt')).read_text().strip())
    hard=cfg['winners']['hard']
    h=cfg['methods'][hard]
    hybrid=cfg['methods'][cfg['winners']['hybrid']]
    item('M4 selected hard strategy',h['prompt'])
    if hybrid['prompt']!=h['prompt']:item('M4 hybrid strategy',hybrid['prompt'])
    item('M4 hard and hybrid template','System\n'+SYSTEM+'\n\nUser\n'+strong_v2.USER_TEMPLATE.removesuffix(
             'Write the complete explanation now.')+'Writing strategy:\n{selected_strategy}'+END)
    sections.append('The optimizer sees a task, metric definitions, the best available strategies with actual training diagnostics, and a fixed format instruction. We show the static text with a history slot. No article-specific facts are copied into the strategy.')
    for key,root in [('original',ROOT/'results_2_5/H5'),('32',D/'hard/32'),('56',D/'hard/56')]:
        messages=[read(root/str(i)/'optimizer.json')['messages'] for i in range(1,6)]
        save(path/f'optimizer_{key}.json',dict(rounds=messages))
        chunks=messages[0][0]['content'].split('\n\n')
        template='\n\n'.join([*chunks[:2],'{ranked_training_records}',chunks[-1]])
        if key!='56':item('M4 optimizer '+key,template)
    sections.append(r'\subsection{Soft prompt initialization}')
    sections.append(r'The string begins with a newline. We repeat its 31 token IDs cyclically to obtain 32 embedding rows. The trained $32\times2560$ matrix has 81,920 continuous parameters. The text below only specifies initialization. The optimizer is AdamW with learning rate 0.01, no weight decay, gradient clipping at norm 1, and five epochs of paired updates.')
    item('Initializer',P1['init_text'])
    (A/'APPENDIX_PROMPTS.tex').write_text('\n\n'.join(sections)+'\n')


def main():
    cfg=frozen()
    primary=short(cfg['primary'])
    w=cfg['winners']
    soft,hard,hyb=map(short,[w['soft'],w['hard'],w['hybrid']])
    hs,hh=map(short,cfg['hybrid_components'])
    m=cfg['methods'][cfg['primary']]
    desc={'soft':'选中的 E4 向量与 Strong V2 原始模板一起使用。当前部署不需要 H5。',
          'hard':'选中的 H5 指令放在用户消息的写作策略槽内。当前部署不需要连续向量。',
          'hybrid':'在选中的 H5 文本模板上插入选中的 E4 向量，使用同一次前向生成摘要。'}[m['family']]
    en={'soft':'It uses a learned soft prompt with the original Strong V2 template.',
        'hard':'It uses the selected natural-language strategy without continuous vectors.',
        'hybrid':'It combines the independently optimized strategy and continuous prompt at inference.'}[m['family']]
    text=r"""# M4 方法与复现说明

**正式主方法为 @P@，由 Dev 选定。** @DESC@ 下文同时说明三个候选族及其严格消融。O 指原始配置，C2 的两个后缀依次代表软提示和硬提示的训练设置。

## 从在线规划到离线优化

输入是一篇分节文章、必须出现的标题和顺序、一个用户指定的焦点以及摘要预算 $B$。同一篇文章的两个请求只改变关注的主题。M3 先用模型生成带思考过程的计划，再让模型写摘要。M4 把训练样本的评价反馈用于构造向量或改写指令。部署时不需要教师、规划、事实标注、NLI、GLIDER 或二次筛选。

1. 对训练请求生成教师答案，计算配对质量，输出监督摘要及权重。
2. 在原始 Strong V2 模板下训练 E4，保存连续向量。同时独立在固定写作策略槽中进行 H5 搜索，保存最佳文本。
3. 在 Dev 之前冻结三个软提示、三个硬提示、九个直接组合及四个历史对照的定义。对齐请求后以四预算等权 Macro J 分族和总体选模。
4. 固定主方法、三类胜者及组合所需组件。线上只对固定输入生成一次，Test 不参与调整。

## 反馈与打分

对每个完整交换对，令 $F$ 和 $G$ 分别为两个请求的焦点与背景关键事实覆盖率均值。NLI 在摘要切分单元与每条已核实事实间求最大蕴含概率，阈值为 0.5。$E$ 为两方向的有符号覆盖变化均值，$C$ 为两个结构通过值的平均。以上均用比例。令 $H=2FG/(F+G)$，分母为零时取零。先算配对分数 $J=0.5H+0.3E+0.2C$，再按文章、预算等权平均。禁止对汇总后的 FEC 和 BEC 重新取调和平均作为 E-FAS。

## E4 软提示

教师为 Simple、Strong V1、Strong V2 和 M3。每篇文章和预算用同一位教师的两条答案，取配对 J 最大者，平分时以上述顺序为准。训练权重在该规模的所有配对上归一化，$w_i=\exp(3J_i)/\operatorname{mean}_j\exp(3J_j)$。输入只包含文章、任务、预算和标题，Gold Facts 仅参与离线评分。

Strong V2 用户正文结束后、用户回合结束标记之前放入 32 个连续向量。初始化文字以换行开头，用 Qwen 分词得到 31 个 ID，循环补足 32 行。初始化字符串见附录。每行维度 2560，共 81,920 个 FP32 可训练参数，前向时转为模型的 BF16。基础模型 4,022,468,096 个参数全部冻结。每步输入一个完整交换对，先对各自的目标摘要 Token 取平均负对数似然，再将两个请求平均并乘配对权重。文档、提示、计划、填充、EOS 不计入监督。AdamW 学习率 0.01，权重衰减 0，梯度范数上限 1，训练种子 42。固定 5 轮，直接使用第 5 轮向量。32 篇和 56 篇分别有 128、224 对，即 640、1,120 次更新。原 E4 只有 8 篇、单一 300 预算、40 步。固定因果前缀可共享 KV，损失逻辑复用 Phase 1.5。不可微评价器不参与梯度计算。

## H5 硬提示

同一个 Qwen3-4B 在离线阶段兼作优化器和摘要生成器。初始策略是 Strong V1、Strong V2、去除首尾空白的 E0 初始化文本和原 H3 搜索胜者。它们在同一策略槽内评分。优化器看到任务、指标方向、按得分从低到高排列的历史前五名、每预算的严重遗漏、断句上限、结构问题和最差焦点切换等匿名反馈。当前实现不使用 H6 或 C5 的附加惩罚。可编辑区域不包含原文、预算、用户请求和输出格式。

温度 0.8，每轮接收 4 个新候选，5 轮，种子为 5300 加 100 倍轮次再加本轮已抽样数。采样最多 112 Token，候选长 8–96 Token，按规范化字符串去重，过滤修改固定字段、具体标题和诊断术语的提案。每轮最多 6 组、每组 8 次抽样。每个有效候选使用对应规模全部文章和全部四预算的贪心输出评分。14 篇一块只用于控制显存。最终比较包括初始策略在内的全部 24 个候选，只保留按训练 Macro J 排名的胜者用于组合。两组扩大规模实验都保留了 E0 文字起点，完全相同的推理输入只执行一次。

原 H5 用 16 篇和 150、300 两个预算，胜者来自第 5 轮。H5-32 和 H5-56 的文本相同不意味着两次搜索的代价或分数相同。原版 H5 文本来自此前训练搜索，训练规模差异之外还有预算范围差异。

## C2 直接组合与选择

对每一对 E4、H5，先在固定模板中写入一次 H5，保留文章、焦点、标题、预算和输出提示，再在用户回合末尾插入 E4 的 32 个位置。移除虚拟位置后输入 ID 与硬提示分支完全一致。组合不反传、不再搜索。过去的 C3 固定硬指令并重新训练放在 system 开头的向量，也改变了位置和模板，因此不能把 C2 与 C3 的差异当作纯训练效应。

正式 Train 共 56 篇，固定种子 53004 排序抽取前 32 篇作为嵌套子集。Dev 8 篇，每预算 16 个请求。按未舍入的 Macro J 降序，完全平分时依次取总推理 Token 少、预算间 J 总体标准差小、方法 ID 字典序靠前的一项。差距小于 0.005 只标记为接近。GLIDER 不参与选模。最佳软提示 @S@，最佳硬提示 @H@，最佳组合 @C@，对应独立组件 @CS@ 与 @CH@。Test 16 篇、每预算 32 请求，冻结后仅执行一次评价。

## 推理和费用

M4 的 Thinking 关闭，单次贪心解码，最大新增位置为 $B-3$。最终展示文本含标题并重新分词检查 $B$。生成 Token 可含 EOS。M3 两次调用的输入均计费，计划 Token 已含 reasoning。Simple 多次逐节调用，固定外部标题只计展示长度。输入包含虚拟位置。表中总量为输入加全部生成。离线训练和搜索成本单列，评审不计入在线生成量。"""
    latex=r"""\section{Method}
\paragraph{Task.}
Each request specifies a document, ordered section headings, a focus topic and a token budget $B$. The paired request changes the focus while keeping the source and budget fixed. M3 generates a plan and then an explanation. We use offline feedback to optimize a continuous prompt, a textual strategy, or their direct combination. All three variants make one greedy generation call at inference.

\paragraph{Pair-level feedback.}
Let $F$ and $G$ be the mean focus and background essential coverage within a pair. A fact is covered if a summary unit reaches an entailment probability of at least 0.5. Let $E$ be the mean change in coverage for the two topics when each becomes the focus. Let $C$ be the fraction of structurally valid outputs in the pair. We use proportions and retain the sign of $E$. Our selection score is
\begin{equation}
 H=\frac{2FG}{F+G},\qquad J=0.5H+0.3E+0.2C.
\end{equation}
We set $H=0$ if $F+G=0$. We average pair scores across articles within each budget, then give each budget equal weight. The harmonic mean is computed before aggregation.

\paragraph{Feedback-weighted distillation.}
For each training pair $i$, we select both summaries from the same teacher with the highest $J_i$. The teachers are Simple, Strong V1, Strong V2 and M3, in tie-breaking order. Gold facts are available only to the scorer. For $N$ training pairs, we set
\begin{equation}
 w_i=\frac{N\exp(3J_i)}{\sum_{j=1}^N\exp(3J_j)}.
\end{equation}
Let $y_{ir}$ be the selected summary for request $r$ and $x_{ir}$ its input. With the base model frozen, we minimize the mean of
\begin{equation}
 \mathcal{L}_i=-\frac{w_i}{2}\sum_{r=1}^2
 \frac{\sum_t\log p_\theta(y_{irt}\mid x_{ir},y_{ir,<t};P)}
 {|y_{ir}|}.
\end{equation}
Only target text contributes to the loss. We insert $P$ before the end marker of the user turn in the Strong V2 template. Its 32 rows are initialized by cycling through the token embeddings of a 31-token instruction. The $32\times2560$ matrix is the only trainable parameter. We use AdamW with learning rate 0.01, zero weight decay, a gradient norm limit of 1, one pair per step and five epochs.

\paragraph{Textual optimization.}
We initialize the search with two manual strategies, the soft initialization text and the earlier H3 winner. Frozen Qwen3-4B proposes four new instructions per round for five rounds at temperature 0.8. The optimizer sees the best five available strategies, scores, metric definitions and anonymized training errors by budget. We reject duplicates and attempts to alter fixed task fields. Accepted candidates contain 8--96 tokens. Each is scored on the entire training subset using greedy decoding. We retain the highest training Macro J across the seeds and all proposals.

\paragraph{Direct hybrid and model selection.}
We insert the learned vectors into the user turn of the optimized textual template, without joint updates. Removing the virtual positions recovers the hard prompt token sequence. We cross three soft settings with three hard settings and include each standalone component. We select by unrounded development Macro J. Ties favor lower total token use, then lower standard deviation across budgets, then the method identifier in lexical order. The primary method is @P@. @EN@ Qwen3-4B uses greedy decoding with thinking disabled and a generation limit of $B-3$ tokens. We check the displayed text against the full budget, including headings."""
    for k,v in {'@P@':primary,'@S@':soft,'@H@':hard,'@C@':hyb,'@CS@':hs,'@CH@':hh,'@DESC@':desc,'@EN@':en}.items():
        text=text.replace(k,v)
        latex=latex.replace(k,v)
    (A/'M4_METHOD.md').write_text(text+'\n')
    (A/'M4_METHOD.tex').write_text(latex+'\n')
    append_prompts(cfg)

if __name__=='__main__':main()
