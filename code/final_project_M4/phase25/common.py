import json
import os
from pathlib import Path
from random import Random
from m4.core import ROOT, M3, data, score, read_yaml, save_rows, aligned, digest, write_metadata as save

OUT = Path(os.getenv('P25_OUT', ROOT/'results_2_5')).resolve()
if not (OUT.is_relative_to(ROOT/'results_2_5') or OUT.is_relative_to(ROOT/'runs'/'phase25')):
    raise ValueError("Use a dedicated Phase 2.5 directory")
OLD = ROOT/'results_2'
C = read_yaml(ROOT/'phase25.yaml')
B = C['budgets']
ARMS = C['arms']
P1 = read_yaml(ROOT/'phase1.yaml')
INIT = P1['init_text']
H3 = (OLD/'H3/best.txt').read_text().strip()
SOFT = {'E0': ROOT/'results/checkpoints/soft_0.safetensors',
        **{k: ROOT/f'results_1_5/{k}/epoch_5.safetensors' for k in ('E3','E4')}}


def read(path):
    return json.loads(path.read_text())


def lock(path, value):
    if path.exists():
        if read(path) != value:
            raise RuntimeError(f'Immutable inputs changed: {path}')
    else:
        save(path, value)


def dataset():
    OUT.mkdir(exist_ok=True, parents=True)
    old = read(OLD/'manifest.json')
    for src in (ROOT/'results',ROOT/'results_1_5'):
        assert read(src/'manifest.json') == old
    for name,h in old['sha256'].items():
        assert digest((M3/name).read_bytes()) == h
    articles, orig = data.load_inputs(M3/'data','train')
    allrows = data.derive_requests(orig)
    ids = {r['request_id']:r['doc_id'] for r in allrows}
    trained = list(dict.fromkeys(ids[x] for x in old['train']))
    excluded = set(old['titles'])
    assert excluded == set(trained) | {ids[x] for x in old['validation']}
    n = C['train_articles']-len(trained)
    fresh = Random(C['split_seed']).sample(sorted(set(articles)-excluded), n+C['validation_articles'])
    docids = {'train': trained+fresh[:n], 'validation':fresh[n:]}
    assert not set(docids['validation']) & (set(docids['train']) | excluded)
    def collect(docs):
        out = []
        for b in B:
            for d in docs:
                p = [r for r in allrows if r['doc_id']==d and r['budget_tokens']==b]
                assert len(p)==2 and p[0]['pair_id']==p[1]['pair_id'] and p[0]['focus_topic_id']!=p[1]['focus_topic_id']
                out.extend(p)
        return out
    rows = {k:collect(v) for k,v in docids.items()}
    chosen = {d:articles[d] for v in docids.values() for d in v}
    manifest = dict(config=C,source='final_project_M3/data/train',old_manifest=digest((OLD/'manifest.json').read_bytes()),
                    docs=docids,titles={d:a['title'] for d,a in chosen.items()},previously_seen=sorted(excluded),
                    requests={k:[r['request_id'] for r in v] for k,v in rows.items()})
    lock(OUT/'manifest.json',manifest)
    return chosen, rows['train'], rows['validation']


def subset(rows,b):
    return [r for r in rows if r['budget_tokens']==b]


def key(prompt):
    return digest(prompt.encode())[:20]


def folder(prompt):
    return OUT/'train'/key(prompt)
