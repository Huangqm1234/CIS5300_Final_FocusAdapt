import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]/'outputs/budget_scaling_v2/qwen3_4b/analysis'


def main():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    rows=json.loads((ROOT/'comparison.json').read_text())
    outcomes=[('complete','Topic completeness (diagnostic)'),
              ('focus_essential_coverage','Focus Essential Coverage'),
              ('essential_coverage','Essential Background Coverage'),
              ('essential_fas','Essential-FAS'),
              ('focus_swap_essential_fact_gain','Signed Essential Focus-Swap Gain')]
    fig,axes=plt.subplots(5,2,figsize=(10,14),layout='constrained')
    for i,(key,label) in enumerate(outcomes):
        for j,split in enumerate(('dev','test')):
            ax=axes[i,j]
            for arm,color in [('S','#3266ad'),('P1','#c65c24'),('P2','#16835d')]:
                group=[r for r in rows if r['split']==split and r['arm']==arm]
                values=[r[key]/r['requests'] if key=='complete' else r[key] for r in group]
                ax.plot([r['budget'] for r in group],values,marker='o',color=color,label=arm)
            ax.set_title(split.title()+': '+label,fontsize=10)
            ax.set_xticks([150,250,300,500]);ax.set_xlabel('Global maximum Qwen tokens')
            ax.set_ylabel('Fraction' if key!='focus_swap_essential_fact_gain' else 'Signed gain')
            ax.grid(alpha=.25);ax.axhline(0,color='gray',lw=.7);ax.legend(loc='best')
        lower=min(ax.get_ylim()[0] for ax in axes[i]);upper=max(ax.get_ylim()[1] for ax in axes[i])
        for ax in axes[i]: ax.set_ylim(lower,upper)
    fig.suptitle('Frozen Qwen3-4B comparison: Simple (S), Pure Strong v1 (P1), Pure Strong v2 (P2)')
    for extension in ('png','pdf'): fig.savefig(ROOT/f'essential_comparison.{extension}',dpi=180)
    plt.close(fig)


if __name__=='__main__': main()
