import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from project import ROOT, M4, METHODS, SLATE, prediction, requests
from final_project_M3.src.common import atomic_write
from final_project_M3.src import data, plan_generate, simple_baseline, strong_v1, strong_v2


def generate(method, articles, rows, rebuilt):
    import torch
    from m4.core import load_generator
    from phase3.engine import Runtime
    from phase4.dev import execute
    from phase6.compose import compose

    with torch.inference_mode(), TemporaryDirectory() as temp:
        if method in ('Simple', 'Strong_V1', 'Strong_V2', 'M3'):
            model = load_generator()
            source = {'Simple': simple_baseline, 'Strong_V1': strong_v1,
                      'Strong_V2': strong_v2, 'M3': plan_generate}[method]
            options = {'Simple': {'mode': 'strict'},
                       'M3': {'plan_tokens': 3072, 'thinking_plan': True}}.get(method, {})
            for r in rows:
                yield source.generate_request(r, articles[r['doc_id']], model.tokenizer,
                                              model, method, **options)
            return
        if method == 'lead':
            from types import SimpleNamespace
            from transformers import AutoTokenizer
            tok = AutoTokenizer.from_pretrained(M4 / 'models/Qwen3-4B', local_files_only=True)
            run = SimpleNamespace(tok=tok, articles=articles)
        else:
            run = Runtime(articles, feedback=False)
        for b in data.BUDGETS:
            batch = [r for r in rows if r['budget_tokens'] == b]
            if not batch:
                continue
            path = Path(temp) / method / str(b) / '0'
            path.mkdir(parents=True)
            if method in ('M4', 'lead'):
                yield from compose(run, batch, 'aligned' if method == 'M4' else 'lead', path)
            else:
                spec = SLATE[method].copy()
                if 'soft' in spec:
                    size = spec['soft']
                    if rebuilt:
                        folder = M4 / 'rebuilt' / size
                        info = json.loads((folder / 'manifest.json').read_text())
                        if info['size'] != size:
                            raise ValueError('Rebuilt checkpoint size mismatch')
                        spec.update(checkpoint=str(folder / 'prompt.safetensors'), sha256=info['sha256'])
                    elif not (M4 / spec['checkpoint']).is_file():
                        raise FileNotFoundError(f'Run python code/train.py --size {size} and use --rebuilt')
                yield from execute(run, batch, method, spec, path)[0]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--method', choices=METHODS, default='M4')
    parser.add_argument('--split', choices=['dev', 'test'], default='test')
    parser.add_argument('--budget', type=int, choices=data.BUDGETS)
    parser.add_argument('--rebuilt', action='store_true')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    dest = args.output.resolve()
    if dest.is_relative_to(ROOT / 'output') or dest.exists():
        parser.error('Choose a new path outside the submitted output directory')
    articles, rows = requests(args.split)
    if args.budget:
        rows = [r for r in rows if r['budget_tokens'] == args.budget]
    preds = [prediction(x) for x in generate(args.method, articles, rows, args.rebuilt)]
    if [p['request_id'] for p in preds] != [r['request_id'] for r in rows]:
        raise ValueError('Prediction order mismatch')
    dest.parent.mkdir(exist_ok=True, parents=True)
    atomic_write(dest, ''.join(json.dumps(x, ensure_ascii=False) + '\n' for x in preds))
    print(args.method, len(preds), dest)


if __name__ == '__main__':
    main()
