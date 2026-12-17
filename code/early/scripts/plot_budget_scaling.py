import json
from pathlib import Path

ANALYSIS = Path(__file__).resolve().parents[1] / 'outputs/budget_scaling/qwen3_4b/analysis'
BUDGETS = (150, 250, 300, 500)


def plots(runs):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    columns=[('mean_tokens','Actual displayed Qwen tokens'),('mean_budget_utilization','Budget utilization'),
             ('focus_essential_coverage','Focus essential coverage'),('essential_coverage','Essential background coverage'),
             ('focus_swap_essential_fact_gain','Essential focus-swap gain'),('essential_fas','Essential-FAS')]
    fig,axes=plt.subplots(2,6,figsize=(22,7),constrained_layout=True)
    for i,split in enumerate(('dev','test')):
        for ax,(key,label) in zip(axes[i],columns):
            for method,color in [('simple_strict','#3266ad'),('pure_strong','#c65c24')]:
                rows=[r for r in runs if r['split']==split and r['method']==method]
                ax.plot([r['budget'] for r in rows],[r[key] for r in rows],marker='o',color=color,label='S' if method=='simple_strict' else 'P')
            ax.set_title(split.title()+': '+label);ax.set_xticks(BUDGETS);ax.set_xlabel('Maximum budget');ax.grid(alpha=.25)
            if 'gain' in key: ax.axhline(0,color='gray',lw=.8)
            ax.legend()
    fig.savefig(ANALYSIS/'budget_curves.png',dpi=180)
    fig.savefig(ANALYSIS/'budget_curves.pdf')
    plt.close(fig)


if __name__ == '__main__':
    plots(json.loads((ANALYSIS/'summary.json').read_text()))
