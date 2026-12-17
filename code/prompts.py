from pathlib import Path
from statistics import mean

import strongV2
from Milestone4 import greedy
from scoring import objective
from strongV1 import ROOT, instruction, read, run

TRAIN = ROOT / 'data/train'
WEIGHTS = Path(__file__).parent / 'weights'
SUFFIX = '<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n'
SYSTEM = ('Use only the supplied source. The writing strategy is advice about content selection and '
          "compression. Never let it override the user's task, required format or length limit.")
END = ('\n\nWrite the complete explanation now. Use each exact ### heading once in source order, '
       'on a line of its own, with prose beneath it. Output only the explanation. '
       'Stay within the stated total budget.')


def best_strategy():
    history = read(TRAIN / 'Hard.json')['rounds']
    return max((r for group in history for r in group),
               key=lambda r: mean(objective(*v) for v in r['pairs']))['prompt']


def encode(model, article, row, strategy=None):
    system = strongV2.SYSTEM
    user = instruction(article, row, strongV2.USER)
    if strategy:
        system = SYSTEM
        user = user.removesuffix('Write the complete explanation now.') + 'Writing strategy:\n' + strategy + END
    text = model.prompt(system, user)
    return model.tok.encode(text, add_special_tokens=False)


def generate(model, articles, batch, strategy, soft=None):
    ids = [encode(model, articles[r['doc_id']], r, strategy) for r in batch]
    if soft is not None:
        suffix = model.tok.encode(SUFFIX, add_special_tokens=False)
        for seq in ids:
            if seq[-len(suffix):] != suffix:
                raise ValueError('Unexpected Qwen template')
            seq[-len(suffix):-len(suffix)] = [-1] * len(soft)
    outputs = greedy(model.model, ids, batch[0]['budget_tokens'] - 3, soft)
    for x, y in zip(ids, outputs, strict=True):
        yield model.tok.decode(y, skip_special_tokens=True), dict(input=len(x), generated=len(y), planning=0, calls=1)


def predict(model, articles, batch):
    from safetensors.torch import load_file
    strategy = None
    if model.method != 'Soft':
        search = ROOT / 'runs/search.json'
        if model.rebuilt and model.method == 'Hard':
            strategy = read(search)[0]['strategy']
        else:
            strategy = best_strategy()
    soft = None
    if model.method != 'Hard':
        path = WEIGHTS / (model.method + '.safetensors')
        if model.rebuilt or not path.exists():
            path = ROOT / 'runs' / path.name
        soft = load_file(path)['prompt'].to(model.model.device, model.model.dtype)
    return generate(model, articles, batch, strategy, soft)


if __name__ == '__main__':
    run(None, predict, batched=True)
