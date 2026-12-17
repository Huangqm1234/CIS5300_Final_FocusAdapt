import argparse
import json
import random
from statistics import mean

from project import M4, ROOT, SLATE, requests, score
import torch
from m4.core import digest, load_generator
from phase15.students import PairPrompt, CFG
from phase4.soft import Cache


def train(size):
    spec = SLATE['E4-' + size]
    folder = M4 / 'rebuilt' / size
    folder.mkdir(parents=True, exist_ok=True)
    articles, rows = requests('train')
    index = {r['request_id']: r for r in rows}
    teachers = score.read_jsonl(ROOT / 'data/train' / f'teacher_{size}.jsonl')
    targets = [dict(index[t['request_id']], generated_text=t['summary']) for t in teachers]
    weights = {}
    for i in range(0, len(targets), 2):
        a, b = targets[i:i+2]
        if (a['pair_id'] != b['pair_id'] or a['focus_topic_id'] == b['focus_topic_id']
                or teachers[i]['weight'] != teachers[i+1]['weight'] or a['pair_id'] in weights):
            raise ValueError('Expected distinct focus-swap pairs with equal weights')
        weights[a['pair_id']] = teachers[i]['weight']
    if abs(mean(weights.values()) - 1) > 1e-7 or min(weights.values()) < 0:
        raise ValueError('Invalid training weights')
    engine = load_generator()
    torch.manual_seed(CFG['training_seed'])
    strategy = PairPrompt(engine, CFG)
    strategy.pair_weights = {}
    if size == 'Orig':
        inputs = strategy.prepare_batches(articles, targets, dict.fromkeys(index, 1))
        batches = dict(zip(weights, inputs, strict=True))
        for pid, batch in batches.items():
            strategy.pair_weights[tuple(batch.ids)] = weights[pid]
        get_batch = batches.__getitem__
    else:
        get_batch = Cache(strategy, articles, targets, weights).get
    rng = random.Random(CFG['training_seed'])
    for epoch in range(1, CFG['epochs'] + 1):
        ids = list(weights)
        rng.shuffle(ids)
        losses = [strategy.step(get_batch(k))['weighted_ce'] for k in ids]
        print(f'Epoch {epoch}  weighted CE {mean(losses):.5f}', flush=True)
    path = folder / 'prompt.safetensors'
    strategy.save(path)
    print(path, 'original hash match', digest(path.read_bytes()) == spec['sha256'])
    (folder / 'manifest.json').write_text(json.dumps({'sha256': digest(path.read_bytes()),
        'size': size, 'steps': len(weights) * CFG['epochs'], **strategy.audit()}, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--size', choices=['Orig', '32', '56'], required=True)
    train(parser.parse_args().size)
