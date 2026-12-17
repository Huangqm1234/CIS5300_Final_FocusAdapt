from pathlib import Path
import csv,sys
from statistics import mean
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
from matplotlib.colors import to_rgb
from matplotlib.ticker import StrMethodFormatter

ROOT=Path(__file__).resolve().parent
B=[150,250,300,500]
M=['Simple','Strong_V1','Strong_V2','M3','aligned']
ALL=M+['C2-56-Orig','lead']
labels=['Simple','Strong V1','Strong V2','M3','M4']
names=dict(zip(ALL,labels+['Original M4','Extraction only']))
ink='#172637'; secondary='#485766'; grid='#dbe2e8'
colors=['#707780','#c45a08','#168965','#176bad','#bd204e']
red=colors[-1]
markers=['o','s','^','D','*']
sizes=[7.7,7.6,9,8.1,13.8]
styles=[(0,(4,2)),(0,(6,2,1.2,2)),(0,(1.25,1.45)),'-','-']
widths=[1.9,2.05,2.2,2.4,2.65]
mpl.rcParams.update({'font.family':'DejaVu Sans','font.size':11.5,'axes.labelsize':12,
 'axes.edgecolor':secondary,'axes.linewidth':.85,'text.color':ink,'axes.labelcolor':ink,
 'xtick.color':secondary,'ytick.color':secondary,'xtick.labelsize':10.8,'ytick.labelsize':10.8,
 'xtick.major.size':3.6,'ytick.major.size':0,'xtick.major.pad':5,'ytick.major.pad':6,
 'axes.spines.right':False,'axes.spines.top':False,'axes.axisbelow':True,
 'legend.frameon':False,'pdf.fonttype':42,'ps.fonttype':42,'svg.fonttype':'path',
 'hatch.linewidth':.9,'svg.hashsalt':'focusadapt-test-m4','axes.unicode_minus':True})
def read(path):
    with path.open() as f:return list(csv.DictReader(f))
def close(a,b): assert abs(float(a)-float(b))<1e-9,(a,b)
datafile=ROOT/'figure_data.csv'
if '--refresh' in sys.argv:
    test=ROOT.parent/'test'
    pairs=read(test/'pairs.csv')
    hist=read(ROOT.parents[1]/'phase5/results/comparison.csv')
    rows=[]
    for r in read(test/'comparison.csv'):
        name,b=r['method'],r['budget']
        if name not in ALL:continue
        p=[z for z in pairs if z['method']==name and (b=='Macro' or z['budget']==b)]
        assert len(p)==int(r['pairs'])==(64 if b=='Macro' else 16)
        assert len({z['pair_id'] for z in p})==len(p)
        for z in p:
            x,y=float(z['FEC']),float(z['BEC'])
            close(z['EFAS'],2*x*y/(x+y) if x+y else 0.)
        for k in ['FEC','BEC','EFAS','EG','completeness','generated','displayed']:
            close(r[k],mean(float(z[k]) for z in p))
        plan=0.
        if name=='M3':
            old=next(x for x in hist if x['method']==name and x['budget']==b)
            plan=float(old['planning_tokens'])
            close(float(old['summary_tokens'])+plan,r['generated'])
        draft=float(r['generated']) if name=='aligned' else 0.
        rows.append(dict(method=name,budget=b,pairs=len(p),**{k:r[k] for k in
             ['FEC','BEC','EFAS','EG','completeness','generated','displayed','total','J']},
             summary=float(r['generated'])-plan-draft,planning=plan,draft=draft))
    with datafile.open('w',newline='') as f:
        w=csv.DictWriter(f,rows[0].keys(),lineterminator='\n');w.writeheader();w.writerows(rows)
D={(r['method'],r['budget']):r for r in read(datafile)}
def v(m,k,b='Macro'):return float(D[m,str(b)][k])
def vec(m,k):return np.array([v(m,k,b) for b in B])
for m in ALL:
    for k in ['FEC','BEC','EG','EFAS','completeness','generated','planning','draft']:
        close(v(m,k),np.mean(vec(m,k)))
    assert np.allclose(vec(m,'generated'),sum(vec(m,k) for k in ['planning','summary','draft']))
for b in B+['Macro']:
    assert max(M,key=lambda m:v(m,'EFAS',b))=='aligned'
    close(v('aligned','completeness',b),1);close(v('Simple','completeness',b),1)

def save(f,name):
    for ext in ['pdf','svg','png']:
        f.savefig(ROOT/(name+'.'+ext),dpi=600 if ext=='png' else 144,facecolor='white',
                  metadata={'Creator':'FocusAdapt'} if ext=='pdf' else None)
    if '--preview' in sys.argv:
        f.savefig(ROOT/('preview_'+name+'.png'),dpi=125,facecolor='white')
    plt.close(f)

def axis(f,rect):
    a=f.add_axes(rect)
    a.grid(axis='y',linewidth=.75,color=grid)
    a.tick_params(top=False,right=False)
    return a
def title(a,t,tag=None):
    if tag:
        a.text(0,1.055,'('+tag+')',transform=a.transAxes,fontsize=14,fontweight='bold',va='bottom')
    a.text(.093 if tag else 0,1.055,t,transform=a.transAxes,fontsize=13.5,
           fontweight='bold',va='bottom')
def props(i):
    return dict(color=colors[i],marker=markers[i],markersize=sizes[i],lw=widths[i],
                markeredgecolor='white',markeredgewidth=.9,linestyle=styles[i])
def legend(f,y,compact=False,scores=False):
    handles=[Line2D([],[],**props(i)) for i in range(5)]
    entries=labels
    if scores:
        entries=[f"{names[m]}  {100*v(m,'EFAS'):.2f}" for m in M]
        f.text(.082,y,'Macro E-FAS (%)',fontsize=11.3,weight='bold',ha='left',va='center')
    l=f.legend(handles,entries,ncol=5,loc='center',bbox_to_anchor=(.604 if scores else .5,y),fontsize=10.4 if compact else 11.3,
           handlelength=1.65 if compact or scores else 2.3,handletextpad=.52,columnspacing=.86 if compact else (1.25 if scores else 1.9),
           borderaxespad=0,borderpad=0)
    l.get_texts()[-1].set_color(red);l.get_texts()[-1].set_weight('bold')
def scatter(a,tag=None):
    title(a,'Focus and background coverage',tag)
    a.set(xlim=(0,36),ylim=(0,71),xticks=np.arange(0,36,5),yticks=[0,20,40,60])
    a.set_xlabel('Background essential coverage (%)',labelpad=6)
    a.set_ylabel('Focus essential coverage (%)',labelpad=7)
    pos=[(8,-4,'left'),(-9,0,'right'),(9,-6,'left'),(-10,6,'right'),(-11,7,'right')]
    for i,m in enumerate(M):
        x,y=v(m,'BEC')*100,v(m,'FEC')*100
        dx,dy,align=pos[i]
        if i==4:
            a.plot([x,x,0],[0,y,y],lw=1,ls=(0,(3,3)),color=red,alpha=.43,zorder=1)
            a.scatter(x,y,s=455,color=red,alpha=.105,linewidth=0,zorder=2)
        a.plot(x,y,ms=[9,9,10.5,10,18][i],marker=markers[i],mec='white',mew=1,color=colors[i],zorder=3)
        a.annotate(names[m],(x,y),xytext=(dx,dy),textcoords='offset points',ha=align,va='center',
                   weight='bold' if i>=3 else 'medium',color=colors[i],size=11.7,
                   bbox=dict(facecolor='white',edgecolor='none',pad=.7) if i==2 else None)
def lines(a,kind,tag=None):
    title(a,{'EG':'Focus adaptation','completeness':'Structural completeness','EFAS':'Balanced coverage'}[kind],tag)
    a.set(xlim=(130,520),xticks=B)
    a.set_xlabel('Token budget',labelpad=6)
    if kind=='EG':
        a.set(ylim=(-8,55),yticks=[0,10,20,30,40,50])
        a.set_ylabel('Essential fact gain (pp)',labelpad=7)
        a.axhline(0,lw=1,color='#778493',ls=(0,(3,3)))
    elif kind=='EFAS':
        a.set(ylim=(0,55),yticks=np.arange(0,51,10))
        a.set_ylabel('E-FAS (%)',labelpad=7)
    else:
        a.set(ylim=(-4,108),yticks=np.arange(0,101,20))
        a.set_ylabel('Complete summaries (%)',labelpad=7)
    for i,m in enumerate(M):
        if kind=='completeness' and i in [0,4]:continue
        a.plot(B,100*vec(m,kind),**props(i),zorder=i+2)
    if kind=='completeness':

        a.plot(B,[100]*4,ls='-',color=red,lw=2.7,marker='*',ms=16,mec='white',mew=.65,zorder=5)
        a.plot(B,[100]*4,ls=(0,(4,2)),color=colors[0],lw=1.25,marker='o',ms=5.8,mec='white',mew=.8,zorder=6)
        a.text(152,89,'M4 and Simple both reach 100%',fontsize=10.4,color=ink,weight='medium')

        a.plot([150],[0],marker='s',ms=10,mfc='none',mec=colors[1],mew=1.25,zorder=8)
def cost(a,tag=None):
    title(a,'Decoding cost per request',tag)
    a.set_ylim(0,1980)
    a.set_yticks([0,500,1000,1500])
    a.yaxis.set_major_formatter(StrMethodFormatter('{x:,.0f}'))
    a.set_xlim(-.52,3.56);a.set_xticks(range(4),[str(x) for x in B])
    a.tick_params(axis='x',length=0,pad=8)
    a.set_xlabel('Token budget',labelpad=6)
    a.set_ylabel('Mean decoded tokens',labelpad=7)
    for i,m in enumerate(M):
        x=np.arange(4)+(i-2)*.16
        a.bar(x,vec(m,'summary'),width=.142,color=colors[i],zorder=2)
        if i==3:
            a.bar(x,vec(m,'planning'),bottom=vec(m,'summary'),width=.142,facecolor='#d7e8f6',
                  edgecolor=colors[i],lw=.95,hatch='///',zorder=3)
        if i==4:
            a.bar(x,vec(m,'draft'),width=.142,facecolor=red,edgecolor='white',hatch='..',lw=.32,zorder=4)
        if i in (3,4):
            for xx,val in zip(x,vec(m,'generated')):
                dx=4.5 if i==4 and val>=100 else 0
                a.annotate(f'{val:,.0f}',(xx,val),xytext=(dx,4),textcoords='offset points',ha='center',va='bottom',
                           fontsize=9.2,color=colors[i],weight='bold')

    a.legend([Patch(fc=colors[0]), Patch(fc=colors[3]),
              Patch(fc=colors[1]), Patch(fc='#d7e8f6',ec=colors[3],hatch='///'),
              Patch(fc=colors[2]), Patch(fc=red,ec='white',hatch='..')],
             [labels[0],'M3 summary',labels[1],'M3 planning',labels[2],labels[4]],
             ncol=3,loc='upper center',bbox_to_anchor=(.5,1.01),borderaxespad=0.25,
             fontsize=10.1,columnspacing=1.5,labelspacing=.42,handlelength=1.55,
             handletextpad=.48,borderpad=0)
def four():
    f=plt.figure(figsize=(11.4,8.15))
    legend(f,.965,scores=True)
    boxes=[(.082,.579,.389,.292),(.581,.579,.393,.292),(.082,.09,.389,.292),(.581,.09,.393,.292)]
    a,b,c,d=[axis(f,r) for r in boxes]
    scatter(a,'a');lines(b,'EG','b');lines(c,'completeness','c');cost(d,'d')
    save(f,'FocusAdapt_M4')
def separate():
    for key,name in [('a','coverage'),('b','gain'),('c','completeness'),('d','tokens'),('e','efas')]:
        f=plt.figure(figsize=(6.35,4.6))
        if key not in ('a','d'):legend(f,.955,True)
        a=axis(f,[.137,.164,.823,.70 if key in ('a','d') else .615])
        if key=='a':scatter(a,key)
        elif key=='d':cost(a,key)
        else:lines(a,{'b':'EG','c':'completeness','e':'EFAS'}[key],key)
        save(f,key+'_'+name)
    f=plt.figure(figsize=(11.4,4.53))
    legend(f,.942)
    lines(axis(f,[.082,.165,.389,.607]),'EG','b')
    lines(axis(f,[.581,.165,.393,.607]),'completeness','c')
    save(f,'bc_gain_completeness')
def balance():
    f=plt.figure(figsize=(11.4,4.0))
    scatter(axis(f,[.082,.18,.385,.677]),'a')
    a=f.add_axes([.62,.18,.357,.677])
    title(a,'Balanced coverage (E-FAS)','b')
    a.set_xlim(0,40);a.set_ylim(-.5,4.5)
    a.set_xticks([0,10,20,30,40])
    a.grid(axis='x',color=grid,linewidth=.75)
    a.set_yticks(range(5),labels)
    a.set_xlabel('Mean pairwise E-FAS (%)',labelpad=6)
    for i,m in enumerate(M):
        val=v(m,'EFAS')*100
        a.barh(i,val,color=colors[i],height=.57)
        a.text(val+.8,i,f'{val:.2f}',color=colors[i] if i>=3 else ink,
               fontsize=11.4,weight='bold' if i>=3 else 'normal',va='center')
    t=a.get_yticklabels()[-1];t.set_color(red);t.set_weight('bold')
    save(f,'FocusAdapt_balance')
def full():
    f=plt.figure(figsize=(9.3,4.53))
    ax=f.add_axes([.02,.025,.96,.96]);ax.axis('off')
    ax.set_xlim(0,8.6);ax.set_ylim(-.2,8.9)
    ax.text(0,8.35,'Balanced coverage by token budget',weight='bold',fontsize=16)
    ax.text(8.55,8.35,'Test set   /   E-FAS (%)',color=secondary,ha='right',fontsize=11)
    for j,h in enumerate(['Method','150','250','300','500','Macro']):
        ax.text(0 if not j else j*1.22+1.85,7.67,h,ha='left' if not j else 'center',va='center',
                color=secondary,weight='bold',size=11)
    for i,(m,t) in enumerate(zip(ALL,['Simple','Strong V1','Strong V2','M3','M4 (Qwen-guided)','Original M4','Extraction only'])):
        y=6.74-i*.935-(.19 if i>=5 else 0)
        if i==5:ax.axhline(y+.56,linewidth=1,color=secondary)
        ax.text(0,y,t,ha='left',va='center',weight='bold' if i==4 else 'normal',color=red if i==4 else ink)
        for j,b in enumerate([*B,'Macro']):
            x=3.07+1.22*j
            val=v(m,'EFAS',b)*100
            tone=(np.array(to_rgb('#123d5a'))-1)*(val/53)**1.2+1
            ax.add_patch(Rectangle((x-.59,y-.444),1.18,.888,color=tone,lw=0))
            ax.text(x,y,f'{val:.2f}',ha='center',va='center',color='white' if val>32 else ink,
                    weight='bold' if val==max(v(n,'EFAS',b)*100 for n in ALL) else 'normal',fontsize=11.4)
    ax.text(0,.03,'Darker cells indicate higher pairwise coverage. Bold scores mark the maximum in each column.',size=10.15,color=secondary)
    save(f,'FocusAdapt_all_methods')
four();separate();balance();full()
