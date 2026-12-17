import argparse
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BUDGETS = (150, 250, 300, 500)
FIELDS = ('request_id', 'pair_id', 'doc_id', 'focus_topic_id', 'required_topic_ids', 'budget_tokens')
QWEN = ('Qwen/Qwen3-4B', '1cfa9a7208912126459214e8b04321603b3df60c')
SYSTEM = """You are an assistant producing a source-grounded explanation.
Cover every required topic and prioritize information relevant to the user's specified focus.
Use only the supplied source. Do not invent facts.
Output only the explanation, using the exact required topic headings in source order."""

USER = """Article: {title}

Full source excerpts:
{source}

Required topics (in source order):
{required_topic_labels}

User's focus topic: {focus_topic_label}

Total maximum output length: {budget_tokens} Qwen tokens, including headings and separators.

Write the complete explanation now."""


def read(path):
    with path.open(encoding='utf-8') as f:
        return json.load(f) if path.suffix == '.json' else [json.loads(line) for line in f]


def inputs(split):
    folder = ROOT / 'data' / split
    articles = {a['doc_id']: a for a in read(folder / 'articles.json')}
    rows = sorted(read(folder / 'requests.json'), key=lambda r: r['budget_tokens'])
    return articles, rows


def load(cls, model, **kwargs):
    name, revision = model
    local = Path(os.getenv('FOCUSADAPT_MODELS', ROOT / 'models')) / name.split('/')[-1]
    return cls.from_pretrained(local if local.is_dir() else name, revision=revision, **kwargs)


def source(article):
    return '\n\n'.join(f"### {t['label']}\n{t['text']}" for t in article['topics'])


def focus(article, row):
    return next(t['label'] for t in article['topics'] if t['topic_id'] == row['focus_topic_id'])


class Qwen:
    def __init__(self):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.tok = load(AutoTokenizer, QWEN, padding_side='left')
        self.model = load(AutoModelForCausalLM, QWEN, dtype=torch.bfloat16, device_map={'': 0}).eval()

    def size(self, text):
        return len(self.tok.encode(text, add_special_tokens=False))

    def prompt(self, system, user, thinking=False):
        messages = [dict(role='system', content=system), dict(role='user', content=user)]
        return self.tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                            enable_thinking=thinking)

    def decode(self, system, user, cap, planning=False):
        import torch
        from transformers import GenerationConfig
        prompt = self.prompt(system, user, planning)
        x = self.tok(prompt, return_tensors='pt', add_special_tokens=False).to(self.model.device)
        n = x.input_ids.shape[1]
        options = {}
        if planning:
            torch.manual_seed(0)
            options = dict(temperature=0.6, top_p=0.95, top_k=20)
        cfg = GenerationConfig(do_sample=planning, max_new_tokens=cap, **options,
                               eos_token_id=self.model.generation_config.eos_token_id,
                               pad_token_id=self.tok.pad_token_id)
        ids = self.model.generate(**x, generation_config=cfg)[0, n:].tolist()
        self.cost['input'] += n
        self.cost['generated'] += len(ids)
        self.cost['calls'] += 1
        if planning:
            self.cost['planning'] = len(ids)
            end = self.tok.convert_tokens_to_ids('</think>')
            ids = ids[len(ids) - ids[::-1].index(end):] if end in ids else []
        return self.tok.decode(ids, skip_special_tokens=True)


def instruction(article, row, template):
    return template.format(title=article['title'], source=source(article),
                           required_topic_labels='\n'.join(f"### {t['label']}" for t in article['topics']),
                           focus_topic_label=focus(article, row), budget_tokens=row['budget_tokens'])


def strong(model, article, row, system=SYSTEM, template=USER):
    return model.decode(system, instruction(article, row, template), row['budget_tokens'] - 3)


def run(method, predict, *, batched=False):
    parser = argparse.ArgumentParser()
    parser.add_argument('--split', choices=['dev', 'test'], default='test')
    parser.add_argument('--budget', type=int, choices=BUDGETS)
    parser.add_argument('--output', type=Path)
    if method is None:
        parser.add_argument('method', choices=['Hard', 'Soft', 'Hybrid'])
        parser.add_argument('--rebuilt', action='store_true')
    args = parser.parse_args()
    method = method or args.method
    suffix = f'_{args.budget}' if args.budget else ''
    dest = args.output or ROOT / 'runs' / args.split / f'{method}{suffix}.jsonl'
    if dest.exists() or dest.resolve().is_relative_to(ROOT / 'output'):
        parser.error('Choose a new output file outside output/')
    import torch
    articles, rows = inputs(args.split)
    model = Qwen()
    model.method = method
    model.rebuilt = getattr(args, "rebuilt", False)
    predictions = []
    with torch.inference_mode():
        for b in [args.budget] if args.budget else BUDGETS:
            batch = [r for r in rows if r['budget_tokens'] == b]
            if batched:
                outputs = predict(model, articles, batch)
            else:
                outputs = []
                for r in batch:
                    model.cost = dict(input=0, generated=0, planning=0, calls=0)
                    outputs.append((predict(model, articles[r['doc_id']], r), model.cost))
            for r, (text, cost) in zip(batch, outputs, strict=True):
                if model.size(text) > b:
                    raise ValueError(f"Budget exceeded for {r['request_id']}")
                predictions.append({**{k: r[k] for k in FIELDS}, 'generated_text': text, **cost})
            print(method, b, len(batch), flush=True)
    dest.parent.mkdir(exist_ok=True, parents=True)
    with dest.open('x', encoding='utf-8') as f:
        for p in predictions:
            print(json.dumps(p, ensure_ascii=False), file=f)
    print(dest)


if __name__ == '__main__':
    run('Strong_V1', strong)
