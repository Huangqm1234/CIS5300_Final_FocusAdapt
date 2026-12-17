from phase6.summary import read,P,B,S
import csv
from statistics import mean
mode,=read(P/'confirm.json')['methods']
def records(name):return list(csv.DictReader((P/name).read_text().splitlines()))
summary={(r['method'],r['budget']):float(r['J']) for r in records('confirm.csv')}
pairs={(r['method'],r['doc'],r['budget']):float(r['J']) for r in records('confirm_pairs.csv')}
deltas=sorted(mean(pairs[mode,d,str(b)]-pairs['M3',d,str(b)] for b in B) for d in S['groups']['confirm'])
w,h=995,611
out=[f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">',
'<rect width="100%" height="100%" fill="white"/>',
'<style>text {font-family:system-ui,sans-serif;fill:#162c40} .mid{text-anchor:middle} .end{text-anchor:end}</style>']
def text(x,y,t,size=15,weight=400,style=''):
    out.append(f'<text x="{x}" y="{y}" class="{style}" font-size="{size}" font-weight="{weight}">{t}</text>')
def rect(x,y,w,h,c):out.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{c}"/>')
text(44,43,'FocusAdapt   /   M4 and baselines',26,700)
text(44,73,'Internal check   ·   36 Train articles reserved for this round   ·   144 focus-swap pairs   ·   Higher J is better',16)
arms=[('Simple','#94a6b6','Simple'),('M3','#355879','M3'),(mode,'#007c73','M4 / '+mode),('lead','#c08838','Extraction only')]
for k,(_,color,label) in enumerate(arms):
    rect(47+198*k,96,13,13,color)
    text(69+198*k,109,label)
for i in range(7):
    y=340-33*i
    rect(88,y,855,1,'#dee5e9')
    text(73,y+4,f'{i/10:.1f}',13,400,'end')
for i,b in enumerate([*map(str,B),'macro']):
    x=117+i*171
    for k,(method,c,_) in enumerate(arms):
        val=summary[method,b]
        height=330*val
        rect(x+29*k,340-height,25,height,c)
    text(x+55,365,'B = '+b if i<4 else 'Macro J',15,600,'mid')
text(44,410,'Per-article change in J, M4 minus M3',19,600)
text(945,410,f'{sum(d>1e-10 for d in deltas)} of 36 articles improved',15,500,'end')
y0=531
rect(88,y0,855,1,'#34465a')
scale=min(96/max(deltas),41/abs(min(deltas))) if min(deltas)<0 else 96/max(deltas)
for i,d in enumerate(deltas):
    dh=scale*d
    rect(91+23.7*i,y0-max(0,dh),19,abs(dh),'#007c73' if d>0 else '#b45439')
text(79,535,'0',14,400,'end')
text(44,592,f'Each bar averages the same four budgets. Range {min(deltas):+.3f} to {max(deltas):+.3f}.',14)
out.append('</svg>')
(P/'comparison.svg').write_text('\n'.join(out))
