import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter,StrMethodFormatter,MaxNLocator
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Patch
import numpy as np
from .tables import short,readcsv
from .common import *

OUT=A/'figures'
INK='#1e2d3c'
GRID='#dfe4e8'
GRAY,ORANGE,GREEN,BLUE='#737373','#D55E00','#009E73','#0072B2'
PURPLE,RED,GOLD='#7852a3','#b22c60','#956305'
BASECOL=[GRAY,ORANGE,GREEN,BLUE]
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8.7,'axes.titlesize':10.4,'axes.titleweight':'bold',
    'axes.titlepad':10,'axes.titlelocation':'left','axes.edgecolor':GRID,'axes.labelcolor':INK,'text.color':INK,
    'xtick.color':INK,'ytick.color':INK,'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,
    'lines.markersize':5.7,'legend.fontsize':8.0,'pdf.fonttype':42,'savefig.facecolor':'white'})


def chart(title,x,y,h=3.25):
    fig,ax=plt.subplots(figsize=(6.85,h))
    ax.set_title(title)
    ax.set_axisbelow(True)
    ax.grid(axis='y',color=GRID,lw=.6)
    ax.tick_params(length=0,pad=5)
    ax.set(xlabel=x,ylabel=y)
    return fig,ax


def savefig(fig,slug,caption,rows):
    table(OUT/(slug+'.csv'),rows)
    for ext in ['pdf','png']:
        fig.savefig(OUT/(slug+'.'+ext),bbox_inches='tight',dpi=320,pad_inches=.09)
    (OUT/(slug+'.tex')).write_text('\n'.join([r'\begin{figure*}[t]',r'\centering',
        r'\includegraphics[width=0.97\textwidth]{figures/'+slug+'.pdf}',r'\caption{'+caption+'}',
        r'\label{fig:fa-'+slug.replace('_','-')+'}',r'\end{figure*}','']))
    plt.close(fig)


def scatter(values,colors,pareto=False):
    x,y=('total_tokens','J') if pareto else ('BEC','FEC')
    pts=[]
    for n,r in values.items():
        m=r['macro']
        ok=not any((z['macro'][x]<=m[x] and z['macro'][y]>=m[y]) and
            (z['macro'][x]<m[x] or z['macro'][y]>m[y]) for z in values.values())
        pts.append(dict(method=n,**{x:m[x],y:m[y]},**({'efficient':ok} if pareto else {})))
    fig,ax=chart('Test quality and total inference cost' if pareto else 'Focus and background coverage on Test',
        'Total inference tokens per request (log scale)' if pareto else 'Background essential coverage',
        'Macro J' if pareto else 'Focus essential coverage',3.7)
    if pareto:
        front=sorted([v for v in pts if v['efficient']],key=lambda r:r[x])
        ax.plot([v[x] for v in front],[v[y] for v in front],ls='--',color=GRAY,zorder=1,lw=1)
        ax.set_xscale('log')
        ax.set_xticks([2500,3000,4000,6000,9000,12000])
        ax.xaxis.set_major_formatter(StrMethodFormatter('{x:,.0f}'))
        ax.minorticks_off()
    else:
        for axis in [ax.xaxis,ax.yaxis]:axis.set_major_formatter(PercentFormatter(1))
    for r in pts:
        marker='D' if r.get('efficient') else 'o'
        ax.scatter(r[x],r[y],s=42,c=colors[r['method']],marker=marker,edgecolor='white',linewidth=.65,zorder=4)
    ax.margins(x=.20,y=.18)
    fig.canvas.draw()
    coords=[ax.transData.transform((r[x],r[y])) for r in pts]
    occ=[(a-5,b-5,a+5,b+5) for a,b in coords]
    for r,(u,v) in zip(pts,coords):
        label=short(r['method'])
        w=6.6*len(label)+7
        opts=[(dx,dy) for dx in [-w/2-7,w/2+7,w+14,-w-14,0] for dy in range(-126,127,3)]
        for dx,dy in sorted(opts,key=lambda d:d[0]**2+d[1]**2):
            l,m,h,t=u+dx-w/2,v+dy-9,u+dx+w/2,v+dy+9
            if not (ax.bbox.contains(l,m) and ax.bbox.contains(h,t)):continue
            if all(h<L or l>H or t<M or m>T for L,M,H,T in occ):
                occ.append((l,m,h,t))
                break
        ax.annotate(label,(r[x],r[y]),xytext=(dx*72/fig.dpi,dy*72/fig.dpi),textcoords='offset points',
            ha='center',va='center',fontsize=8,arrowprops=dict(arrowstyle='-',lw=.55,color=GRAY,shrinkB=4))
    savefig(fig,'05_pareto' if pareto else '01_coverage',
      'Test Macro J versus total input and generated tokens. Diamonds mark nondominated methods. Lower cost and higher J are preferred.' if pareto else
      'Essential fact coverage for the requested focus and all background topics, averaged equally across the four Test budgets.',pts)


def curves(test,colors,cfg):
    for key,slug,title,ylabel,caption in [
       ('EG','02_gain','Focus adaptation across Test budgets','Essential gain (pp)','Signed change in essential coverage when a topic becomes the focus. The dashed reference line marks zero gain.'),
       ('completeness','03_structure','Structural completeness across Test budgets','Structure pass rate','Fraction of Test requests satisfying all official section requirements. Passing this check does not guarantee a complete final sentence.'),
       ('truncation','12_truncation','Estimated truncation across Test budgets','Estimated truncation rate','Length-limit stops with evidence of unfinished output. This is a diagnostic, not an official FocusAdapt-V2 metric.')]:
        fig,ax=chart(title,'Output budget (tokens)',ylabel)
        pts=[]
        for i,n in enumerate([*BASE,cfg['primary']]):
            vals=[test[n]['budgets'][str(b)][key] for b in B]
            ax.plot(B,[x*100 if key=='EG' else x for x in vals],color=colors[n],marker='os^DX'[i],
                markeredgecolor='white',markeredgewidth=.45,lw=2.1 if i==4 else 1.3,ls=[':','--','-.','-','-'][i],label=short(n))
            pts.extend(dict(method=n,budget=b,**{key:v}) for b,v in zip(B,vals))
        ax.set_xticks(B)
        if key=='EG':ax.axhline(0,ls='--',color=GRAY,lw=.7)
        else:
            ax.set_ylim(-.04,1.04)
            ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.legend(ncol=5,loc='upper center',bbox_to_anchor=(.5,-.20),frameon=False,columnspacing=1.15,handletextpad=.4)
        savefig(fig,slug,caption,pts)


def bars(test,colors,cfg):
    fig,axes=plt.subplots(1,2,figsize=(7.2,3.5),gridspec_kw={'width_ratios':[1.32,1]})
    data=[]
    for i,(n,r) in enumerate(test.items()):
        m=r['macro']
        v=m['summary_tokens'];p=m['planning_tokens']
        axes[0].barh(i,v,color=colors[n])
        axes[0].barh(i,p,left=v,color='#c5dded',edgecolor=BLUE,hatch='////',linewidth=.35)
        axes[1].barh(i,m['total_tokens'],color=colors[n])
        for ax,z,offset in zip(axes,[v+p,m['total_tokens']],[18,175]):
            ax.text(z+offset,i,f'{z:,.0f}',va='center',fontsize=8)
        data.append(dict(method=n,**{k:m[k] for k in ['input_tokens','summary_tokens','planning_tokens','generated_tokens','total_tokens']}))
    for j,ax in enumerate(axes):
        ax.set_yticks(range(len(test)),[short(n) for n in test] if j==0 else ['']*len(test))
        ax.set_title(['Generated tokens','Input + generation'][j])
        ax.invert_yaxis()
        ax.set_xlim(0,max(v[['generated_tokens','total_tokens'][j]] for v in data)*1.32)
        ax.xaxis.set_major_locator(MaxNLocator(4))
        ax.tick_params(length=0,pad=5)
        ax.grid(axis='x',color=GRID,lw=.6)
        ax.set_axisbelow(True)
    axes[0].legend(handles=[Patch(facecolor='#c5dded',edgecolor=BLUE,hatch='////',label='Planning')],loc='lower right',frameon=False)
    savefig(fig,'04_tokens','Mean Test tokens per request. Planning counts reasoning once. Total inference includes all calls and virtual input positions.',data)
    names=cfg['hybrid_components']+[cfg['winners']['hybrid']]
    fig,ax=chart('Matched component ablation on Test','Output budget (tokens)','J')
    pts=[]
    for j,n in enumerate(names):
        vals=[test[n]['budgets'][str(b)]['J'] for b in B]+[test[n]['macro']['J']]
        ax.bar(np.arange(5)+(j-1)*.255,vals,width=.235,color=colors[n],label=short(n))
        pts.extend(dict(method=n,budget=b,J=v) for b,v in zip([*B,'Macro'],vals))
    ax.set_xticks(range(5),list(map(str,B))+['Macro'])
    ax.legend(frameon=False,ncol=3,loc='upper center',bbox_to_anchor=(.5,-.2))
    savefig(fig,'06_ablation','The frozen hybrid and the exact soft and hard components used to construct it. No joint updates are applied.',pts)


def devplots():
    raw=read(D/'dev/complete.json')['results']
    vals=np.array([[raw[f'C2-{s}-{h}']['macro']['J'] for h in S] for s in S])
    fig,ax=plt.subplots(figsize=(5.6,3.3))
    ax.imshow(vals,aspect='auto',cmap=LinearSegmentedColormap.from_list('hybrid',['#f2f6f9','#b4d5ea','#00548a']))
    ax.set(xticks=range(3),yticks=range(3),xticklabels=['Original','32','56'],yticklabels=['Original','32','56'],
           xlabel='Hard prompt training setting',ylabel='Soft prompt training setting')
    ax.tick_params(length=0,pad=6)
    ax.set_title('Direct hybrid selection on Dev')
    data=[]
    for (i,j),v in np.ndenumerate(vals):
        ax.text(j,i,f'{v:.4f}',ha='center',va='center',fontsize=11,color='white' if v>vals.min()+np.ptp(vals)*.7 else INK,weight='bold' if v==vals.max() else 'normal')
        data.append(dict(soft=S[i],hard=S[j],J=v))
    savefig(fig,'07_heatmap','Dev Macro J of the nine direct combinations. Both scaled hard searches retained the same text, so their columns coincide.',data)
    fig,ax=chart('Training scale and development performance','Training setting','Macro J')
    data=[]
    for j,(family,ns) in enumerate([('Soft',FAMILIES['soft']),('Hard',FAMILIES['hard']),('Matched hybrid',[f'C2-{s}-{s}' for s in S])]):
        ys=[raw[n]['macro']['J'] for n in ns]
        ax.plot(range(3),ys,marker=['o','^','D'][j],lw=1.8,color=[PURPLE,GOLD,RED][j],label=family)
        data.extend(dict(method=n,setting=s,J=y) for n,s,y in zip(ns,S,ys))
    ax.set_xticks(range(3),['Original','32 articles','56 articles'])
    ax.legend(frameon=False,ncol=3,loc='upper center',bbox_to_anchor=(.5,-.2))
    savefig(fig,'08_scale','Dev Macro J by training setting. Original soft and hard prompts used different training sets and budget ranges. Only the 32- and 56-article runs share the four-budget protocol.',data)
    for slug,file,x,y,title,xlabel,ylabel,cap in [
        ('09_loss','training.csv','epoch','weighted_ce','Soft prompt training loss','Epoch','Mean weighted CE','Online weighted teacher-forcing loss, averaged over paired updates in each epoch.'),
        ('10_convergence','convergence.csv','iteration','J','Hard prompt search on training articles','Round','Best training J','Highest training J so far. Round zero evaluates the four initial strategies. Each subsequent round evaluates four new instructions.')]:
        points=readcsv(D/file)
        fig,ax=chart(title,xlabel,ylabel)
        for n,color in zip(SIZES,[BLUE,RED]):
            rows=[r for r in points if int(r['size'])==n and r[y]]
            ax.plot([int(r[x]) for r in rows],[float(r[y]) for r in rows],'-o',color=color,label=f'{n} articles')
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.ticklabel_format(axis='y',style='plain',useOffset=False)
        ax.legend(frameon=False,ncol=2,loc='upper center',bbox_to_anchor=(.5,-.2))
        savefig(fig,slug,cap,points)
    points=readcsv(D/'teacher_distribution.csv')
    fig,ax=chart('Selected teachers by budget and training scale','Budget / articles','Selected pair share')
    xpos=np.array([2.5*j+i for j in range(5) for i in range(2)])
    base=np.zeros(10)
    for k,t,col in zip(['simple','strong_v1','strong_v2','m3'],BASE,BASECOL):
        vals=np.array([next(float(row['share']) for row in points if row['budget']==b and int(row['size'])==n and row['teacher']==k)
                          for b in list(map(str,B))+['Macro'] for n in SIZES])
        ax.bar(xpos,vals,bottom=base,color=col,width=.88,label=short(t))
        base+=vals
    ax.set_xticks(xpos,[f'{b}\n{n}' for b in list(map(str,B))+['All'] for n in SIZES])
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.legend(ncol=4,frameon=False,loc='upper center',bbox_to_anchor=(.5,-.26))
    savefig(fig,'11_teachers','Each training article contributes one pair per budget. Both focus requests in a pair use the same teacher.',points)


def main():
    cfg=frozen()
    test=read(T/'complete.json')['results']
    colors=dict(zip(BASE,BASECOL))
    for n in test:
        if n not in colors:colors[n]={'E4':PURPLE,'H5':GOLD,'C2':RED}[n.split('-')[0]]
    colors.update({'E4-56':'#3c5d5f','C2-Orig-Orig':'#8b5042'})
    scatter(test,colors)
    scatter(test,colors,True)
    curves(test,colors,cfg)
    bars(test,colors,cfg)
    devplots()
    print('Figures',len(list(OUT.glob('*.pdf'))))

if __name__=='__main__':main()
