import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter,StrMethodFormatter,MaxNLocator
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
from .common import *

FIG=D/'figures'
INK='#172c40'
GRAY='#567085'
GRID='#dce4eb'
TEAL='#007a72'
BLUE='#385ca0'
ORANGE='#b1481c'
PURPLE='#81569f'
COLORS=[BLUE,ORANGE,TEAL,PURPLE]
plt.rcParams.update({'text.color':INK,'axes.labelcolor':INK,'xtick.color':INK,'ytick.color':INK,'axes.edgecolor':GRID,
    'font.size':10,'axes.titleweight':'bold','axes.titlelocation':'left','axes.titlepad':14,
    'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'pdf.fonttype':42,'font.family':'DejaVu Sans'})


def rows(path):
    with (D/path).open() as f:return list(csv.DictReader(f))


def finish(fig,name,points):
    table(FIG/(name+'.csv'),points)
    for ext in ('pdf','png'):
        fig.savefig(FIG/f'{name}.{ext}',dpi=190,bbox_inches='tight',facecolor='white',pad_inches=.25)
    plt.close(fig)


def axes(title,x,y,size=(8,4.6)):
    fig,ax=plt.subplots(figsize=size)
    ax.set_axisbelow(True)
    ax.grid(axis='y',color=GRID,lw=.75)
    ax.tick_params(length=0,pad=6)
    ax.set_title(title,fontsize=14)
    ax.set(xlabel=x,ylabel=y)
    return fig,ax


def training(raw):
    fig,ax=axes('Development quality by training scale','Training setting','Macro J')
    data=[]
    for i,(label,ns) in enumerate([('Soft',FAMILIES['soft']),('Hard',FAMILIES['hard']),
                               ('Matched hybrid',[f'C2-{s}-{s}' for s in S])]):
        vals=[raw[n]['macro']['J'] for n in ns]
        ax.plot(range(3),vals,marker=['o','s','D'][i],color=COLORS[i],label=label,lw=2)
        data.extend(dict(family=label,method=n,setting=s,J=v) for n,s,v in zip(ns,S,vals))
    ax.set_xticks(range(3),['Original*','32 articles','56 articles'])
    ax.legend(frameon=False,ncol=3,loc='upper center',bbox_to_anchor=(.5,-.2))
    fig.text(.1,-.18,'* Original soft uses 8 articles and one budget. Original hard uses 16 articles and two budgets.',fontsize=9,color=GRAY)
    finish(fig,'01_scale',data)
    for filename,source,x,y,title,xlabel,ylabel in [
        ('02_loss','training.csv','epoch','weighted_ce','Soft prompt training loss','Epoch','Mean weighted cross-entropy'),
        ('03_search','convergence.csv','iteration','J','Hard prompt optimization on the full training set','Search round  (0 = four seeds)','Best training J so far')]:
        data=rows(source)
        fig,ax=axes(title,xlabel,ylabel)
        for n,color in zip(SIZES,[BLUE,TEAL]):
            r=[p for p in data if int(p['size'])==n and p[y]]
            ax.plot([int(p[x]) for p in r],[float(p[y]) for p in r],'-o',label=f'{n} articles',color=color,lw=2)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.legend(frameon=False)
        finish(fig,filename,data)
    data=rows('teacher_distribution.csv')
    fig,ax=axes('Share of selected focus-swap pairs','Budget and number of training articles','Pair share',(10,4.8))
    ix=np.array([j*2.6+i for j in range(5) for i in [0,1]])
    bottom=np.zeros(10)
    for teacher,label,col in zip(['simple','strong_v1','strong_v2','m3'],TEACH,COLORS):
        vals=np.array([next(float(x['share']) for x in data if x['teacher']==teacher and x['budget']==b and int(x['size'])==n)
                          for b in list(map(str,B))+['Macro'] for n in SIZES])
        ax.bar(ix,vals,bottom=bottom,label=label,color=col,width=.86)
        for x,y,v in zip(ix,bottom,vals):
            if v>=.093:ax.text(x,y+v/2,f'{v:.0%}',color='white',va='center',ha='center',fontsize=8)
        bottom+=vals
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.set_xticks(ix,[f'{b}\nn={n}' for b in list(map(str,B))+['All'] for n in SIZES])
    ax.legend(frameon=False,ncol=4,loc='upper center',bbox_to_anchor=(.5,-.23))
    finish(fig,'04_teachers',data)


def heatmap(raw):
    vals=np.array([[raw[f'C2-{s}-{h}']['macro']['J'] for h in S] for s in S])
    fig,ax=plt.subplots(figsize=(6.4,4.8))
    cmap=LinearSegmentedColormap.from_list('heat',['#eff5f7','#91cdc8','#045957'])
    ax.imshow(vals,cmap=cmap,aspect='auto')
    ax.set(xticks=range(3),yticks=range(3),xticklabels=['Original','32','56'],yticklabels=['Original','32','56'],
           xlabel='Hard prompt training setting',ylabel='Soft prompt training setting')
    ax.set_title('Direct hybrid combinations  /  Dev Macro J',fontsize=14)
    ax.tick_params(length=0,pad=8)
    data=[]
    for (i,j),v in np.ndenumerate(vals):
        ax.text(j,i,f'{v:.4f}',color='white' if v>vals.min()+np.ptp(vals)*.65 else INK,ha='center',va='center',fontsize=15,
                weight='bold' if v==vals.max() else 'normal')
        data.append(dict(soft=S[i],hard=S[j],J=v))
    finish(fig,'05_hybrid',data)


def scatter(raw,selected,frontier=False):
    x,y=('total_tokens','J') if frontier else ('BEC','FEC')
    title='Quality and inference cost  /  Dev Pareto frontier' if frontier else 'Essential fact coverage  /  four-budget mean'
    fig,ax=axes(title,'Total inference tokens per request' if frontier else 'Background coverage',
                'Macro J' if frontier else 'Focus coverage',(10,5.4))
    labels=set(selected['winners'].values())|{'M3','Simple','Strong_V1','Strong_V2','C2-Orig-Orig'}
    data=[]
    for i,(family,ns) in enumerate([('Baseline',list(BASE)),('Soft',FAMILIES['soft']),('Hard',FAMILIES['hard']),('Hybrid',FAMILIES['hybrid'])]):
        for j,n in enumerate(ns):
            a=raw[n]['macro']
            ok=not any(r['macro'][x]<=a[x] and r['macro'][y]>=a[y] and
                   (r['macro'][x]<a[x] or r['macro'][y]>a[y]) for r in raw.values())
            data.append(dict(method=n,family=family,**{x:a[x],y:a[y]},**({'pareto':ok} if frontier else {})))
            ax.scatter(a[x],a[y],label=family if j==0 else None,c=[GRAY,BLUE,ORANGE,TEAL][i],edgecolor='white',
                       zorder=3,s=82 if n in labels else 45,marker=['o','s','^','D'][i])
    if frontier:
        pts=sorted([r for r in data if r['pareto']],key=lambda v:v[x])
        ax.plot([v[x] for v in pts],[v[y] for v in pts],c=TEAL,lw=1.2,alpha=.75)
        ax.set_xscale('log')
        ax.set_xticks([2500,3000,4000,6000,9000,12000])
        ax.xaxis.set_major_formatter(StrMethodFormatter('{x:,.0f}'))
        ax.minorticks_off()
        labels.update(p['method'] for p in pts)
    else:
        for axis in [ax.xaxis,ax.yaxis]:axis.set_major_formatter(PercentFormatter(1))
    ax.margins(.15,.15)
    ax.legend(frameon=False,ncol=4,loc='upper center',bbox_to_anchor=(.5,-.15))
    fig.canvas.draw()
    coords=[ax.transData.transform((r[x],r[y])) for r in data]
    occupied=[(a-5,b-5,a+5,b+5) for a,b in coords]
    for r,(a,b) in zip(data,coords):
        if r['method'] not in labels:continue
        label=r['method'].replace('_',' ')
        w=len(label)*7.8+7
        options=[(dx,dy) for dx in [-w/2-9,w/2+9,w+20,-w-20] for dy in range(-158,159,4)]
        for dx,dy in sorted(options,key=lambda v:v[0]**2+v[1]**2):
            l,m,u,t=a+dx-w/2,b+dy-10,a+dx+w/2,b+dy+10
            if not (ax.bbox.contains(l,m) and ax.bbox.contains(u,t)):continue
            if all(u<L or l>U or t<M or m>T for L,M,U,T in occupied):
                occupied.append((l,m,u,t))
                break
        ax.annotate(label,(r[x],r[y]),xytext=(dx*72/fig.dpi,dy*72/fig.dpi),textcoords='offset points',
                     ha='center',va='center',fontsize=9,arrowprops=dict(arrowstyle='-',lw=.65,color=GRAY,shrinkB=5))
    finish(fig,'09_frontier' if frontier else '06_coverage',data)


def performance(raw,selected):
    order=sorted(METHODS,key=lambda k:-raw[k]['macro']['J'])
    data=[]
    fig,ax=plt.subplots(figsize=(8.5,8.2))
    vals=np.array([[raw[n]['budgets'][str(b)]['J'] for b in B]+[raw[n]['macro']['J']] for n in order])
    ax.imshow(vals,cmap=LinearSegmentedColormap.from_list('hm',['#f1f6f7','#9bd4ce','#035652']),aspect='auto')
    ax.set_xticks(range(5),[f'B = {b}' for b in B]+['Macro'])
    ax.xaxis.tick_top()
    ax.set_yticks(range(len(order)),[n.replace('_',' ') for n in order])
    ax.set_title('Development J by token budget',fontsize=14)
    ax.axvline(3.5,c='white',lw=3)
    ax.tick_params(length=0,pad=7)
    for (i,j),z in np.ndenumerate(vals):
        ax.text(j,i,f'{z:.4f}',ha='center',va='center',color='white' if z>vals.min()+np.ptp(vals)*.66 else INK,
             weight='bold' if z==vals[:,j].max() or j==4 else 'regular')
        data.append(dict(method=order[i],budget=(B+['Macro'])[j],J=z))
    finish(fig,'07_budget',data)
    fig,axes=plt.subplots(1,2,figsize=(11,7.8),sharey=True)
    fig.suptitle('Inference tokens per request  /  four-budget mean',fontsize=15,weight='bold')
    data=[dict(method=n,**{k:raw[n]['macro'][k] for k in ['summary_tokens','planning_tokens','generated_tokens','input_tokens','virtual_tokens','total_tokens']}) for n in order]
    for ax,k,title in zip(axes,['generated_tokens','total_tokens'],['Generated, including planning','Total, including input']):
        vals=[v[k] for v in data]
        ax.barh(range(len(order)),vals,color=[TEAL if n in selected['winners'].values() else GRAY for n in order])
        ax.set_yticks(range(len(order)),[n.replace('_',' ') for n in order])
        ax.tick_params(length=0,pad=7)
        ax.set_xlim(0,max(vals)*1.25)
        ax.xaxis.set_major_formatter(StrMethodFormatter('{x:,.0f}'))
        ax.set_title(title)
        for i,v in enumerate(vals):
            ax.text(v+max(vals)*.02,i,f'{v:,.0f}',va='center',fontsize=9)
    axes[0].invert_yaxis()
    finish(fig,'08_tokens',data)


def main():
    FIG.mkdir(exist_ok=True)
    raw=read(D/'dev/complete.json')['results']
    selected=read(D/'dev/selection.json')
    training(raw)
    heatmap(raw)
    scatter(raw,selected)
    scatter(raw,selected,True)
    performance(raw,selected)
    (D/'plots').mkdir(exist_ok=True)
    save(D/'plots/complete.json',dict(figures=sorted(p.stem for p in FIG.glob('*.png'))))

if __name__=='__main__':main()
