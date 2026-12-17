from phase4.common import *
import hashlib,datetime,shutil,yaml
F=ROOT/'phase5'
T=F/'results'
A=ROOT/'final_report_assets'
R=A/'reproduction'
L=F/'FROZEN_FINAL_CONFIG.yaml'
def now():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def frozen():
    assert L.exists() and sha(L)==read(F/'seal.json')['sha256']
    cfg=read_yaml(L)
    assert sha(D/'dev/selection.json')==cfg['selection_sha256']
    assert sha(D/'freeze/slate.json')==cfg['freeze_sha256']
    for n,s in cfg['methods'].items():
        assert s==read(D/'freeze/slate.json')['models'][n]
        if 'soft' in s:assert sha(ROOT/s['checkpoint'])==s['sha256']
    return cfg

def official_data():
    frozen()
    a,r=data.load_inputs(M3/'data','test')
    m=read(D/'manifest.json')
    assert digest(json.dumps(sorted(a)).encode())==m['test_id_digest'] and len(a)==16
    assert set(a).isdisjoint(m['docs']['dev']+m['docs']['56'])
    rows=ordered(data.derive_requests(r),list(a))
    assert len(rows)==128 and len({x['pair_id'] for x in rows})==64
    return a,rows
