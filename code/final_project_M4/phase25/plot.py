import csv
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator,PercentFormatter,StrMethodFormatter
from .common import OUT,ARMS

palette={'H3-R':'#4c6682','H4':'#a24b11','H5':'#8046a0','H6':'#007467'}
ink='#1a3347'
plt.rcParams.update({'text.color':ink,'axes.labelcolor':ink,'xtick.color':ink,'ytick.color':ink,
                     'font.size':10,'axes.titleweight':'bold','axes.titlepad':13,'axes.titlelocation':'left'})


def load(name):
    with (OUT/name).open() as f:
        return list(csv.DictReader(f))


def clean(ax,axis):
    ax.spines[:].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis=axis,color='#dce4e8',lw=.8)
    ax.tick_params(length=0,pad=7)


def finish(fig,name):
    fig.savefig(OUT/name,dpi=155,bbox_inches='tight',facecolor='white')
    plt.close(fig)


def curves():
    data=load('convergence.csv')
    fig,axes=plt.subplots(1,3,figsize=(13,4.4))
    for ax,k,name in zip(axes,['raw_J','batch_J','truncation'],
                          ['Selected prompt  ·  raw J','New candidates  ·  mean J','Selected prompt  ·  truncation']):
        clean(ax,'y')
        for arm,marker,style in zip(ARMS,'os^D',['-','--','-', '--']):
            pts=[v for v in data if v['arm']==arm]
            xx=[int(v['iteration']) for v in pts]
            ax.plot(xx,[float(v[k]) for v in pts],marker=marker,color=palette[arm],linestyle=style,
                    ms=7,markeredgecolor='white',lw=2,label=arm)
        ax.set_xticks(xx)
        ax.yaxis.set_major_locator(MaxNLocator(5))
        if k=='truncation':
            ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.set_title(name)
        ax.set_xlabel('Search round')
    fig.subplots_adjust(bottom=.23,top=.76,wspace=.30)
    fig.legend(*axes[0].get_legend_handles_labels(),loc='lower center',ncols=4,frameon=False)
    fig.text(.125,.94,'Training only    /    Round 0 uses the initial pool. H4 and H6 select by penalized J.',fontsize=11)
    finish(fig,'convergence.png')


def comparisons():
    allrows=load('comparison.csv')
    rows=[r for r in allrows if r['budget']=='macro' and r['method']!='E0-ID']
    methods=[r['method'] for r in rows]
    fig,axes=plt.subplots(1,2,figsize=(11,6.5),layout='constrained')
    for ax,k,name,col in zip(axes,['input_tokens','generated_tokens'],['Mean prompt positions','Mean generated tokens'],['#50718d','#53647a']):
        clean(ax,'x')
        for i,r in enumerate(rows):
            m=r['method']
            x=float(r[k])
            ax.barh(i,x,height=.55,color=palette.get(m,col))
            ax.text(x+.012*max(float(row[k]) for row in rows),i,f'{x:,.1f}',va='center',size=9)
        ax.set_title(name)
        ax.set_yticks(range(len(methods)),methods)
        ax.invert_yaxis()
        ax.margins(x=.20,y=.03)
        ax.xaxis.set_major_locator(MaxNLocator(5))
        ax.xaxis.set_major_formatter(StrMethodFormatter('{x:,.0f}'))
    fig.suptitle('Online cost per request    /    All calls included, both budgets weighted equally',size=13,weight='bold')
    finish(fig,'tokens.png')
    fig,axes=plt.subplots(1,3,figsize=(12,6.4),layout='constrained')
    for ax,b in zip(axes,['150','300','macro']):
        clean(ax,'x')
        ax.set_title('B = '+b if b!='macro' else 'Macro average')
        ax.set_yticks(range(len(methods)),methods)
        for i,m in enumerate(methods):
            r=next(x for x in allrows if x['budget']==b and x['method']==m)
            x=float(r['J'])
            color=palette.get(m,'#51677a')
            ax.hlines(i,0,x,color=color,lw=1.6)
            ax.plot(x,i,'o',color=color)
            ax.annotate(f'{x:.3f}',(x,i),xytext=(7,0),textcoords='offset points',va='center',fontsize=9)
        ax.set_xlim(min(0,min(float(x['J']) for x in allrows))-.012,max(float(x['J']) for x in allrows)+.095)
        ax.xaxis.set_major_locator(MaxNLocator(5))
        ax.invert_yaxis()
    fig.suptitle('Independent validation    /    Unpenalized paired score J',weight='bold')
    finish(fig,'comparison.png')


if __name__=='__main__':
    curves()
    comparisons()
