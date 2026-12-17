import csv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap,TwoSlopeNorm,Normalize
from matplotlib.ticker import PercentFormatter,StrMethodFormatter
from .common import *
from .tables import table,CONTRASTS

INK='#182d43'
ACCENT='#097873'
GOLD='#a94819'
GRAY='#647489'
GRID='#dce5ea'
COLORS=['#8290a0','#8290a0','#8290a0','#a34714','#8290a0','#315d99','#315d99','#315d99',
        '#00786f','#00786f','#00786f','#00786f']
plt.rcParams.update({'font.family':'DejaVu Sans','text.color':INK,'axes.labelcolor':INK,'axes.edgecolor':GRID,
    'xtick.color':INK,'ytick.color':INK,'font.size':10,'axes.titleweight':'bold','pdf.fonttype':42,
    'axes.spines.top':False,'axes.spines.right':False,'axes.titlelocation':'left','axes.titlepad':14})
BUDGETS=[*map(str,B),'Macro']


def load(name):
    with (D/name).open() as f:
        return list(csv.DictReader(f))


def finish(fig,name,rows):
    table('figures/'+name+'.csv',rows)
    for ext in ('png','pdf'):
        fig.savefig(D/'figures'/(name+'.'+ext),bbox_inches='tight',dpi=180,facecolor='white',pad_inches=.25)
    plt.close(fig)


def grid(field,title,filename,values,labels,pct=False,signed=False,invert=False):
    fig,ax=plt.subplots(figsize=(8.5,.43*len(labels)+1.45))
    lo=min(map(min,values)); hi=max(map(max,values))
    if signed:
        limit=max(abs(lo),abs(hi),.001)
        norm=TwoSlopeNorm(0,-limit,limit)
        cmap=LinearSegmentedColormap.from_list('delta',[GOLD,'#f7f8f8',ACCENT])
    else:
        norm=Normalize(vmin=min(0,lo),vmax=max(.001,hi))
        cmap=LinearSegmentedColormap.from_list('cells',['#f3f7fa','#f3ccae',GOLD] if invert else ['#f3f7fa','#9cd5ce','#035751'])
    ax.imshow(values,aspect='auto',norm=norm,cmap=cmap)
    ax.set_xticks(range(len(BUDGETS)),['B = '+b if b!='Macro' else b for b in BUDGETS])
    ax.xaxis.tick_top()
    ax.set_yticks(range(len(labels)),labels)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0,pad=8)
    ax.axvline(3.5,c='white',lw=4)
    ax.set_title(title,fontsize=14,pad=18)
    rows=[]
    for i,(label,row) in enumerate(zip(labels,values)):
        for j,x in enumerate(row):
            r,g,b,_=cmap(norm(x))
            text=f'{x:.1%}' if pct else (f'{x:+.4f}' if signed else f'{x:.4f}')
            ax.text(j,i,text,ha='center',va='center',color='white' if r*.3+g*.6+b*.1<.52 else INK,
                    weight='bold' if j==4 else 'regular')
            rows.append(dict(method=label,budget=BUDGETS[j],**{field:x}))
    finish(fig,filename,rows)


def scatter(macro,pareto):
    fig,ax=plt.subplots(figsize=(10,5.8))
    x,y=('total_tokens','J') if pareto else ('BEC','FEC')
    rows=[dict(method=m['method'],**{x:float(m[x]),y:float(m[y])},frontier=m['frontier_total_tokens']=='True') for m in macro]
    if pareto:
        front=sorted([r for r in rows if r['frontier']],key=lambda r:r[x])
        ax.plot([r[x] for r in front],[r[y] for r in front],c=ACCENT,lw=1.5,zorder=1)
        ax.set_xscale('log')
        ax.set_xticks([3000,4000,6000,9000,12000,15000])
        ax.xaxis.set_major_formatter(StrMethodFormatter('{x:,.0f}'))
        ax.minorticks_off()
    else:
        ax.xaxis.set_major_formatter(PercentFormatter(1))
        ax.yaxis.set_major_formatter(PercentFormatter(1))
    for i,r in enumerate(rows):
        mark='D' if pareto and r['frontier'] else 'o'
        ax.scatter(r[x],r[y],s=62,c=COLORS[i],edgecolor='white',marker=mark,zorder=3)
    ax.set_xlabel('Total inference tokens per request (log scale)' if pareto else 'Background essential coverage')
    ax.set_ylabel('Macro J' if pareto else 'Focus essential coverage')
    ax.set_title('Quality and total inference cost  /  diamonds are Pareto-efficient' if pareto else 'Focus and background coverage  /  four-budget mean',fontsize=14)
    ax.grid(color=GRID,lw=.7)
    ax.margins(.12,.12)
    fig.canvas.draw()

    pts=[ax.transData.transform((r[x],r[y])) for r in rows]
    occupied=[(u-5,v-5,u+5,v+5) for u,v in pts]
    def fits(rect):
        a,b,c,d=rect
        return ax.bbox.contains(a,b) and ax.bbox.contains(c,d) and all(c<l or a>r or d<m or b>t for l,m,r,t in occupied)
    for i,(u,v) in enumerate(pts):
        r=rows[i]
        w=8*len(r['method'])+6
        options=[(dx,dy) for dy in range(-165,166,4) for dx in (w/2+10,-w/2-10,0,w+25,-w-25)]
        if pareto:
            options=[(x,y) for x,y in options if abs(x)>0]
        for dx,dy in sorted(options,key=lambda xy:xy[0]**2+xy[1]**2):
            rect=(u+dx-w/2,v+dy-10,u+dx+w/2,v+dy+10)
            if fits(rect):
                occupied.append(rect)
                break
        ax.annotate(r['method'],(r[x],r[y]),xytext=(dx*72/fig.dpi,dy*72/fig.dpi),textcoords='offset points',
                     ha='center',va='center',fontsize=9,arrowprops=dict(arrowstyle='-',lw=.65,color=GRAY,shrinkB=4))
    finish(fig,'07_pareto' if pareto else '02_coverage',rows)


def draw():
    data={(r['method'],r['budget']):r for r in load('comparison.csv')}
    for field,title,filename,pct,signed,invert in [
        ('J','Overall quality  /  J','01_quality',False,False,False),
        ('EG','Essential coverage gain after a focus swap  /  signed EG','03_gain',False,True,False),
        ('completeness','Official structural completeness','04_completeness',True,False,False),
        ('truncation','Estimated truncation  /  lower is better','05_truncation',True,False,True)]:
        grid(field,title,filename,[[float(data[n,b][field]) for b in BUDGETS] for n in METHODS],METHODS,pct,signed,invert)
    for pareto in (False,True):
        scatter(load('pareto.csv'),pareto)
    fig,ax=plt.subplots(figsize=(9,5.5))
    rows=[dict(method=n,**{f:float(data[n,'Macro'][f]) for f in ('summary_tokens','planning_tokens','generated_tokens')}) for n in METHODS]
    ax.barh(METHODS,[r['summary_tokens'] for r in rows],color=ACCENT,label='Summary')
    ax.barh(METHODS,[r['planning_tokens'] for r in rows],left=[r['summary_tokens'] for r in rows],color=GOLD,label='Planning')
    for i,r in enumerate(rows):
        ax.text(r['generated_tokens']+10,i,f"{r['generated_tokens']:,.1f}",va='center',fontsize=9)
    ax.invert_yaxis()
    ax.set_xlim(0,max(x['generated_tokens'] for x in rows)*1.13)
    ax.legend(frameon=False,loc='lower right')
    ax.set_title('Generated tokens per request  /  four-budget mean',fontsize=14)
    ax.set_axisbelow(True)
    ax.grid(axis='x',color=GRID)
    finish(fig,'06_generated',rows)
    abl={(r['method'],r['reference'],r['budget']):float(r['delta_J']) for r in load('ablation.csv')}
    grid('delta_J','Matched comparisons  /  change in J','08_ablation',
         [[abl[x,y,b] for b in BUDGETS] for x,y in CONTRASTS],[f'{x} − {y}' for x,y in CONTRASTS],signed=True)
    conv=load('convergence.csv')
    fig,ax=plt.subplots(figsize=(8,3.8))
    for k,color in [('J_search',ACCENT),('J',GOLD)]:
        ax.plot([int(r['iteration']) for r in conv],[float(r[k]) for r in conv],'-o',color=color,label=k)
    ax.grid(color=GRID)
    ax.set_title('C5  /  training scores of the incumbent')
    ax.set_xlabel('Search round  (0 = H5)')
    ax.legend(frameon=False)
    finish(fig,'09_convergence',conv)


if __name__=='__main__':
    draw()
