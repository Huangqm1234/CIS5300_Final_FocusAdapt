from .common import *
from phase4.freeze import select

def main():
    if (F/'seal.json').exists():
        frozen()
        return
    assert read(D/'verify/complete.json')['passed']
    ranked=read(D/'dev/selection.json')
    dev=read(D/'dev/complete.json')['results']
    assert select(dev)==ranked
    cfg=read_yaml(P/'FROZEN_FINAL_CONFIG.yaml')
    assert cfg['winners']==ranked['winners'] and cfg['primary']==ranked['best_m4']
    hashes={}
    for folder in [ROOT/'models/Qwen3-4B',ROOT/'models/nli-deberta-v3-base',P/'models/glider']:
        meta=read(folder/'model_metadata.json')
        for record in meta['files']:
            p=folder/record['rfilename']
            value=sha(p)
            if 'lfs' in record:assert value==record['lfs']['sha256']
            hashes[str(p.relative_to(ROOT))]=value
    for p in [*sorted((M3/'prompts').glob('*.txt')),*(ROOT/x for x in ['phase1.yaml','phase2.yaml','phase25.yaml',
            'phase3.yaml','phase4/config.yaml','phase2/prompts.py','phase3/engine.py','phase4/soft.py','phase4/hard.py',
            'phase4/freeze.py','phase4/dev.py','phase4/glider_batch.py','phase4/stream.py','phase4/judge.py','phase2/decoder.py','phase5/judge.py']),*sorted((P/'selected').glob('*'))]:
        hashes[str(p.relative_to(ROOT.parent))]=sha(p)
    cfg['model_root']='final_project_M4'
    cfg['model_and_source_sha256']=hashes
    cfg['training_configs']={k:read_yaml(ROOT/k) for k in ['phase1.yaml','phase2.yaml','phase25.yaml','phase3.yaml','phase4/config.yaml']}
    cfg['ranking_on_dev']=ranked
    cfg['all_dev_macro_J']={n:x['macro']['J'] for n,x in dev.items()}
    cfg['prompt_sha256']={n:digest(x['prompt'].encode()) for n,x in cfg['methods'].items() if 'prompt' in x}
    cfg['frozen_utc']=now()
    cfg['frozen_ns']=time_ns()
    cfg['test_policy']='All four budgets, 16 articles, one pass per distinct configuration, no selection or model changes'
    L.write_text(yaml.safe_dump(cfg,allow_unicode=True,sort_keys=False))
    shutil.copy2(L,A/L.name)
    lock(F/'seal.json',dict(sha256=sha(L),frozen_utc=cfg['frozen_utc'],primary=cfg['primary']))
    print('sealed before opening Test',cfg['frozen_utc'],cfg['primary'],list(cfg['methods']))

if __name__=='__main__':main()
