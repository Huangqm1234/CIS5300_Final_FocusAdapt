import zipfile,tempfile,subprocess
from .common import *
RAW=A/'raw_results'

def copy(p,q):
    assert p.is_file() and p.stat().st_size<100_000_000,p
    q.parent.mkdir(parents=True,exist_ok=True)
    shutil.copy2(p,q)

def include(p):
    copy(p,R/p.relative_to(ROOT.parent))

def prepare():
    frozen()
    assert read(T/'audit.json')['passed']
    copy(F/'start_body.md',A/'START_HERE.md')
    for k,d in [('test',T),('dev',D/'dev')]:
        for p in d.glob('*/*/*'):
            if p.parent.name in map(str,B) and p.suffix in ('.json','.jsonl','.log'):
                copy(p,RAW/k/p.relative_to(d))
        for p in d.glob('*.json'):copy(p,RAW/k/p.name)
        for p in ((T if k=='test' else D)/'judge').glob('*.json'):copy(p,RAW/k/'judge'/p.name)
        probe=(T if k=='test' else D)/'judge/ratings/probe.json'
        for log in probe.parent.glob('probe*.json'):copy(log,RAW/k/'judge'/log.name)
    for p in [L,F/'seal.json',F/'timing.json',F/'progress.jsonl',D/'manifest.json',P/'FROZEN_FINAL_CONFIG.yaml',*(P/'selected').glob('*'),
              *(D/'freeze').glob('*'),D/'verify/complete.json',P/'PHASE4_REPORT.md',P/'estimate.md',
              *(D/'logs').glob('*.log'),*(D/'logs').glob('*.json'),*(F/'logs').glob('*.log')]:
        copy(p,RAW/p.relative_to(ROOT))
    for p in (D/'hard').glob('*/*/*.json'):
        if p.name in ('optimizer.json','round.json'):copy(p,RAW/'phase4'/p.relative_to(D))
    for size in SIZES:
        for p in [D/f'hard/{size}/best.json',D/f'hard/{size}/top5.json',*(D/f'soft/{size}').glob('*.json*')]:
            copy(p,RAW/'phase4'/p.relative_to(D))
    for p in ROOT.glob('PHASE*REPORT.md'):copy(p,RAW/'exploration'/p.name)
    for p in ROOT.glob('results*/comparison.csv'):copy(p,RAW/'exploration'/p.parent.name/p.name)
    for p in [*ROOT.glob('*.yaml'),ROOT/'env.sh',ROOT/'requirements.txt',P/'config.yaml',P/'README.md',
              ROOT/'download.py',ROOT/'results_2/H3/best.txt',ROOT/'results_2_5/H5/best.txt',*WEIGHTS.values(),SOFT['E0'],
              *(M3/'configs').glob('*.yaml'),*(M3/'prompts').glob('*.txt')]:
        include(p)
    for d in [M3/'src',*(ROOT/n for n in ['m4','phase15','phase2','phase25','phase3','phase4','phase5'])]:
        for suffix in ['*.py','*.sh','*body.tex','*body.md']:
            for p in d.glob(suffix):include(p)
    for p in (M3/'data').glob('*/*.jsonl'):include(p)
    for p in (D/'figures').glob('*'):copy(p,RAW/'phase4'/'figures'/p.name)
    code=(F/'figures.py').read_text()
    adapter='''import csv,json,yaml
from pathlib import Path
A=Path(__file__).resolve().parents[1]
T=A/'raw_results/test'
D=A/'statistics'
B=[150,250,300,500]
S=['Orig','32','56']
SIZES=[32,56]
BASE=['Simple','Strong_V1','Strong_V2','M3']
FAMILIES={'soft':['E4-'+s for s in S],'hard':['H5-'+s for s in S]}
def short(n):return n.replace('_',' ').replace('Orig','O')
def read(p):return json.loads(p.read_text())
def frozen():return yaml.safe_load((A/'FROZEN_FINAL_CONFIG.yaml').read_text())
def readcsv(p):
    with p.open() as f:return list(csv.DictReader(f))
def table(path,rows):
    with path.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        writer.writeheader()
        writer.writerows(rows)
'''
    code=code.replace("from .tables import short,readcsv\nfrom .common import *",adapter)
    code=code.replace("D/'dev/complete.json'","A/'raw_results/dev/complete.json'")
    (R/'replot.py').write_text(code)


def bundle():
    assert all((A/k).exists() for k in ['START_HERE.md','M4_METHOD.md','M4_METHOD.tex','FINAL_RESULTS.md',
               'FINAL_REPORT_NOTES.tex','APPENDIX_PROMPTS.tex',L.name,'reproduction/README.md'])
    index=A/'SHA256SUMS'
    files=[p for p in sorted(A.rglob('*')) if p.is_file() and p!=index]
    for p in files:
        assert not set(p.parts)&{'models','.venv','.git','__pycache__','hf','cache'}
        if p.suffix=='.safetensors':assert p.stat().st_size<500000
    index.write_text(''.join(sha(p)+'  '+str(p.relative_to(A))+'\n' for p in files))
    dest=ROOT/'FocusAdapt_M4_Final_Report_Assets.zip'
    with zipfile.ZipFile(dest.with_suffix('.tmp'),'w',zipfile.ZIP_DEFLATED,compresslevel=5) as z:
        for p in [index,*files]:z.write(p,p.relative_to(ROOT))
    with zipfile.ZipFile(dest.with_suffix('.tmp')) as z,tempfile.TemporaryDirectory() as tmp:
        assert len(z.namelist())==len(files)+1 and z.testzip() is None
        z.extractall(tmp)
        subprocess.run(['sha256sum','--quiet','-c',index.name],cwd=Path(tmp)/A.name,check=True)
    dest.with_suffix('.tmp').replace(dest)
    save(F/'bundle.json',dict(utc=now(),bytes=dest.stat().st_size,files=len(files)+1,sha256=sha(dest),extraction_verified=True))
    print(read(F/'bundle.json'))

if __name__=='__main__':
    import sys
    if 'zip' in sys.argv:bundle()
    else:prepare()
