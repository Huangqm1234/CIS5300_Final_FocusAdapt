from .common import *


def main():
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--confirmed-final-model',required=True,help='ID explicitly approved for the next phase')
    args=parser.parse_args()
    path=P/'FROZEN_FINAL_CONFIG.yaml'
    cfg=read_yaml(path)
    if args.confirmed_final_model!=cfg['primary']:
        parser.error('The confirmed method must match the frozen primary model.')
    checks=read(P/'selected/sha256.json')
    assert digest(path.read_bytes())==checks[path.name]
    assert cfg['budgets']==B and cfg['selection_split']=='dev'
    assert digest((D/'dev/selection.json').read_bytes())==cfg['selection_sha256']
    assert digest((D/'freeze/slate.json').read_bytes())==cfg['freeze_sha256']
    for record in (D/'logs').glob('*_sha256.json'):
        for key,h in read(record).items():assert digest((ROOT.parent/key).read_bytes())==h,key
    for n,spec in cfg['methods'].items():
        if 'checkpoint' in spec:assert digest((ROOT/spec['checkpoint']).read_bytes())==spec['sha256']
        assert read(D/'freeze/slate.json')['models'][n]==spec
    import torch
    from .dev import evaluate_split
    from .judge import run_judges
    from .analysis import export_metrics,statistics
    a,r=data.load_inputs(M3/'data','test')
    manifest=read(D/'manifest.json')
    assert digest(json.dumps(sorted(a)).encode())==manifest['test_id_digest']
    assert not set(a).intersection(manifest['docs']['56']+manifest['docs']['dev'])
    tr=ordered(data.derive_requests(r),list(a))
    assert len(a)==16 and len(tr)==128
    root=P/'future_test'
    root.mkdir(exist_ok=True)
    lock(root/'lock.json',dict(frozen=checks[path.name],requests=[x['request_id'] for x in tr]))
    if not (root/'screen.json').exists():
        with torch.inference_mode():
            result=evaluate_split('test',a,tr,cfg['methods'],root,(root/'lock.json').stat().st_mtime_ns)
        save(root/'screen.json',result)

        import os,sys
        os.execv(sys.executable,[sys.executable,'-m','phase4.evaluate_test',*sys.argv[1:]])
    run_judges('test',list(cfg['methods']),root,root/'judge',a,tr)
    raw=read(root/'screen.json')['results']
    _,pairs=export_metrics(root,raw)
    comparisons=[(x,'M3') for x in raw]+[(cfg['winners']['hybrid'],x) for x in cfg['hybrid_components']]
    statistics(root,raw,pairs,comparisons)
    save(root/'complete.json',dict(primary=cfg['primary'],methods=list(raw)))

if __name__=='__main__':main()
