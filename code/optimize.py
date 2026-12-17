import argparse
import json
import math
import random
import re
from statistics import mean

import torch
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence
from safetensors.torch import save_file

from prompts import TRAIN, SUFFIX, encode, generate
from scoring import Live, measure, pair_score
from strongV1 import ROOT, Qwen, inputs, read

INIT = ('\nPreserve one central claim per background section. Give the focus three specific facts. '
        'Use compact complete sentences, exact headings, and no introduction or conclusion.')
RUNS = ROOT / 'runs'


def train(model, articles, rows, method):
    base = model.model.requires_grad_(False)
    embed = base.get_input_embeddings()
    pad = model.tok.pad_token_id
    index = {r['request_id']: r for r in rows}

    def ids(text):
        return model.tok.encode(text, add_special_tokens=False)

    def tensor(seq):
        return torch.tensor(seq, device=base.device)

    def positions(mask):
        return (mask.long().cumsum(-1) - 1).masked_fill(~mask, 1)

    torch.manual_seed(42)
    suffix = ids(SUFFIX)
    soft = torch.nn.Parameter(embed(tensor((ids(INIT) * 32)[:32])).float())
    optimizer = torch.optim.AdamW([soft], lr=.01, weight_decay=0)
    pairs = read(TRAIN / (method + '.json'))
    weights = []
    for pair in pairs:
        teacher = max(pair['scores'], key=pair['scores'].get)
        assert teacher == pair['teacher']
        weights.append(math.exp(3 * pair['scores'][teacher]))
    scale = mean(weights)
    order = list(range(len(pairs)))
    rng = random.Random(42)
    for epoch in range(5):
        rng.shuffle(order)
        losses = []
        for i in order:
            targets = pairs[i]['targets']
            a, b = [index[k] for k in targets]
            assert a['pair_id'] == b['pair_id'] and a['focus_topic_id'] != b['focus_topic_id']
            seqs = [encode(model, articles[r['doc_id']], r) for r in (a, b)]
            prefix = pad_sequence([tensor(s[:-len(suffix)]) for s in seqs], batch_first=True,
                                  padding_value=pad, padding_side='left')
            mask = prefix.ne(pad)
            with torch.no_grad():
                cache = base.model(input_ids=prefix, attention_mask=mask, position_ids=positions(mask),
                                   use_cache=True).past_key_values
            y = pad_sequence([tensor(ids(s)) for s in targets.values()], batch_first=True, padding_value=-100)
            tail = torch.cat([soft.to(base.dtype), embed(tensor(suffix))])
            x = torch.cat([tail.expand(2, -1, -1), embed(y[:, :-1].masked_fill(y[:, :-1] == -100, pad))], 1)
            mask = torch.cat([F.pad(mask, (0, len(tail)), value=True), y[:, :-1] != -100], 1)
            logits = base(inputs_embeds=x, attention_mask=mask, position_ids=positions(mask)[:, -x.size(1):],
                          past_key_values=cache, logits_to_keep=y.size(1), use_cache=True).logits
            ce = F.cross_entropy(logits.float().transpose(1, 2), y, reduction='none')
            loss = (ce.sum(1) / y.ne(-100).sum(1)).mean() * (weights[i] / scale)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_([soft], 1., error_if_nonfinite=True)
            optimizer.step()
            losses.append(loss.item())
        print(epoch + 1, mean(losses), flush=True)
    save_file({'prompt': soft.detach().cpu()}, RUNS / (method + '.safetensors'))


def evaluate(model, articles, rows, prompt, judge, facts):
    pairs, errors = [], {}
    for budget in (150, 300):
        batch = [r for r in rows if r['budget_tokens'] == budget]
        pred = [dict(r, generated_text=t, **cost)
                for r, (t, cost) in zip(batch, generate(model, articles, batch, prompt), strict=True)]
        cases, gains = [], []
        for i in range(0, len(pred), 2):
            pair = pred[i:i + 2]
            doc = pair[0]['doc_id']
            article = articles[doc]
            gold = [f for f in facts if f['doc_id'] == doc]
            stats = []
            for j, p in enumerate(pair):
                ev = judge(p, pair, article, gold)
                stats.append(measure(p, article, gold, ev))
                m = stats[-1][0]
                misses = [f for f in gold if f['is_essential'] and ev['entailment'][f['fact_id']] < .5]
                n = sum(f['topic_id'] == p['focus_topic_id'] for f in misses)
                missing = [k + 1 for k, t in enumerate(article['topics'])
                           if '### ' + t['label'] not in p['generated_text']]
                case = f'case {i+j+1}, missed {n} focus and {len(misses)-n} background essentials'
                if missing:
                    case += f', omitted sections {missing}'
                if p['generated'] == budget - 3:
                    case += ', hit decoding cap'
                cases.append((m['FEC'] + m['BEC'] + m['completeness'], case))
            score = pair_score(pair, stats)
            gains.append(score['EG'])
            pairs.append(score)
        errors[budget] = [f'{sum(v <= 0 for v in gains)}/{len(gains)} swaps had no positive gain',
                          *(c for _, c in sorted(cases)[:2])]
    metrics = {k: round(mean(p[k] for p in pairs), 6)
               for k in ('J', 'FEC', 'BEC', 'EG', 'completeness', 'budget_utilization')}
    return dict(strategy=prompt, **metrics, training_errors=errors)


@torch.inference_mode()
def search(model, articles, rows):
    data = read(TRAIN / 'Hard.json')
    facts = read(TRAIN / 'facts.json')
    rows = [r for doc in data['articles'] for r in rows if r['doc_id'] == doc]
    judge = Live(False)
    pool = []
    candidates = [s['prompt'] for s in data['rounds'][0]]
    for step in range(6):
        for text in candidates:
            pool.append(evaluate(model, articles, rows, text, judge, facts))
        pool.sort(key=lambda r: -r['J'])
        (RUNS / 'search.json').write_text(json.dumps(pool, indent=2))
        print(step, pool[0]['J'], pool[0]['strategy'], flush=True)
        if step == 5:
            break
        history = [json.dumps(r, separators=(',', ':')) for r in reversed(pool[:5])]
        task = '\n\n'.join([data['task'], *history, data['format']])
        x = model.tok.apply_chat_template([dict(role='user', content=task)], tokenize=False,
                                          enable_thinking=False, add_generation_prompt=True)
        ids = model.tok(x, add_special_tokens=False, return_tensors='pt').input_ids.to(model.model.device)
        candidates = []
        seen = {r['strategy'].lower() for r in pool}
        draws = 0
        while len(candidates) < 4:
            if draws >= 48:
                raise RuntimeError('Candidate budget exhausted')
            torch.manual_seed(5300 + 100 * (step + 1) + draws)
            n = min(4 - len(candidates), 8 - draws % 8)
            out = model.model.generate(input_ids=ids, attention_mask=torch.ones_like(ids), num_return_sequences=n,
                                       max_new_tokens=112, temperature=.8, top_k=0, top_p=1., do_sample=True)
            draws += n
            for seq in out[:, ids.size(1):]:
                text = model.tok.decode(seq, skip_special_tokens=True).strip().strip('"“”').strip()
                if (len(seq) == 112 and seq[-1].item() not in model.model.generation_config.eos_token_id):
                    continue
                if (text.lower() in seen or not 8 <= model.size(text) <= 96 or
                    re.search(r'(?i)[\d#<>\n]|\b(token[s]?|budget|heading[s]?|format|score|prompt|metric[s]?)\b', text)
                    or any(a['title'].lower() in text.lower() for a in articles.values())):
                    continue
                candidates.append(text)
                seen.add(text.lower())


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('method', choices=['Hard', 'Soft', 'Hybrid'])
    method = parser.parse_args().method
    RUNS.mkdir(exist_ok=True)
    model = Qwen()
    articles, rows = inputs('train')
    if method == 'Hard':
        search(model, articles, rows)
    else:
        train(model, articles, rows, method)
