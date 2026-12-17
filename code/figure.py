import csv
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch
from strongV1 import ROOT, BUDGETS

runs = ROOT / 'runs'
with (runs / 'test.csv').open() as f:
    rows = {(r['method'], r['budget']): r for r in csv.DictReader(f)}


def values(method, field):
    return np.array([float(rows[method, str(b)][field]) for b in BUDGETS])


methods = ['Simple', 'Strong_V1', 'Strong_V2', 'M3', 'M4']
colors = ['#707780', '#c45a08', '#168965', '#176bad', '#bd204e']
ink = '#172637'
plt.rcParams.update({'font.size': 13, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.axisbelow': True, 'text.color': ink, 'axes.labelcolor': ink,
                     'axes.edgecolor': '#485766', 'pdf.fonttype': 42})
fig, axes = plt.subplots(4, 1, figsize=(5.95, 13.35))
fig.subplots_adjust(left=.18, right=.97, top=.894, bottom=.036, hspace=.62)
a, b, c, d = axes
for ax, title in zip(axes, ['(a)   Focus and background coverage', '(b)   Focus adaptation',
                           '(c)   Structural completeness', '(d)   Decoding cost per request']):
    ax.set_title(title, loc='left', weight='bold', color=ink, pad=11, size=15)
    ax.grid(axis='y', color='#dbe2e8')
    if ax != a:
        ax.set(xticks=BUDGETS, xlabel='Token budget')
a.set(xlim=(0, 36), ylim=(0, 70), xlabel='Background essential coverage (%)', ylabel='Focus coverage (%)')
b.set(ylim=(-9, 55), ylabel='Essential fact gain (pp)')
c.set(ylim=(-6, 108), ylabel='Complete summaries (%)')
d.set(ylim=(0, 1980), ylabel='Mean decoded tokens', xticks=range(4), xticklabels=BUDGETS)
b.axhline(0, color='#778493', lw=1, ls='--')
x = np.arange(4)
c.text(150, 88, 'Simple and M4 both reach 100%', size=11, color=ink)
handles, labels = [], []
for i, m in enumerate(methods):
    color, label = colors[i], m.replace('_', ' ')
    macro = rows[m, 'Macro']
    style = dict(color=color, marker='os^D*'[i], mec='white', ms=[9,9,11,9,17][i],
                 ls=['--','-.',':','-','-'][i], lw=2.6)
    point = 100 * float(macro['BEC']), 100 * float(macro['FEC'])
    a.plot(*point, **style)
    a.annotate(label, point, xytext=[(8,-4),(-8,2),(8,-9),(-10,3),(9,-6)][i],
               ha='right' if i in (1,3) else 'left', color=color, textcoords='offset points', weight='bold')
    line, = b.plot(BUDGETS, 100 * values(m, 'EG'), **style)
    handles.append(line)
    c.plot(BUDGETS, 100 * values(m, 'completeness'), **style)
    labels.append(f"{label}\n{100 * float(macro['EFAS']):.2f}")
    generated, plan = values(m, 'generated'), values(m, 'planning')
    pos = x + (i - 2) * .163
    d.bar(pos, generated - plan, .15, color=color)
    if m == 'M3':
        d.bar(pos, plan, .15, bottom=generated - plan, color='#d4e8f7', edgecolor=color, hatch='///')
    if m in ('M3','M4'):
        for j, n in zip(pos, generated):
            d.text(j + (.05 if m == 'M4' else 0), n + 37, f'{n:,.0f}', ha='center', color=color, weight='bold', size=10)
fig.text(.5, .987, 'Macro E-FAS (%)', ha='center', weight='bold', size=14)
legend = fig.legend(handles, labels, ncol=5, loc='upper center',
           bbox_to_anchor=(.5, .98), frameon=False, columnspacing=.8, handlelength=1.2,
           handletextpad=.3, fontsize=12)
for text, color in zip(legend.get_texts(), colors):
    text.set(color=color, weight='bold', multialignment='center')
d.legend(handles=[Patch(facecolor='#d4e8f7', edgecolor=colors[3], hatch='///', label='M3 planning')],
         loc='upper left', frameon=False, fontsize=11)
fig.savefig(runs / 'Figure2.pdf')
