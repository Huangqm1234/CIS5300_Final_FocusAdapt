import argparse
import csv
import json
from pathlib import Path
from statistics import mean

from project import M4, ROOT, PREDICTION_FIELDS, data, fingerprint, requests, score

JUDGE = ['FR', 'FF', 'RD', 'TG', 'J-FG']


def replay(predictions, facts, articles, evidence):
    score.validate_inputs(predictions, facts)
    rows = []
    for p, ev in zip(predictions, evidence, strict=True):
        if p['request_id'] != ev['request_id'] or fingerprint(p) != ev['sha256']:
            raise ValueError('Prediction mismatch. Use --live for new predictions.')
        topics = articles[p['doc_id']]['topics']
        text = p['generated_text']
        passed, _ = score.structural_completeness(text, topics)
        verified = [f for f in facts if f['doc_id'] == p['doc_id']
                    and f['verification_status'] == 'verified_by_team']
        probs = ev['entailment']
        if set(probs) != {f['fact_id'] for f in verified} or not all(0 <= v <= 1 for v in probs.values()):
            raise ValueError('Invalid fact evidence')
        decisions = [dict(f, covered=probs[f['fact_id']] >= 0.5) for f in verified]
        focus = p['focus_topic_id']
        per_topic = {k: score.essential_coverage([f for f in decisions if f['topic_id'] == k])
                     for k in p['required_topic_ids']}
        background = score.essential_coverage([f for f in decisions if f['topic_id'] != focus])
        semantic = {'topic_shares': dict.fromkeys(per_topic)}
        fr = dict.fromkeys(per_topic)
        if 'matrix' in ev:
            units = score.split_units(text, topics)
            if len(ev['lengths']) != len(units) or len(ev['matrix']) != len(units):
                raise ValueError('Sentence count mismatch')
            semantic = score.topic_distribution(units, topics, ev['lengths'], ev['matrix'], [])
            fr = ev['FR']
        metrics = {'FEC': per_topic[focus], 'BEC': background, 'Comp.': passed,
                   'FR': fr[focus], 'FF': ev.get('FF'), 'RD': ev.get('RD')}
        rows.append(dict(p, metrics=metrics, output_tokens=ev['tokens'], semantic=semantic,
                         essential_coverage_by_topic=per_topic,
                         judge={'focus_relevance': {k: {'score': v} for k, v in fr.items()}}))
    return rows, score.evaluate_pairs(rows, articles, None)


def live(preds, facts, articles, glider):
    import torch
    from transformers import AutoTokenizer
    from m4.feedback import Feedback, NoJudge
    from phase25.nli import CachedNLI

    tok = AutoTokenizer.from_pretrained(M4 / 'models/Qwen3-4B', local_files_only=True)
    nli = CachedNLI(Feedback(tok, articles).classifier)
    claims = {doc: [f['claim'] for f in facts if f['doc_id'] == doc and
                    f['verification_status'] == 'verified_by_team'] for doc in articles}
    judge = NoJudge()
    if glider:
        from phase4.stream import Continuous
        from phase4.judge import collect
        judge = Continuous(ROOT / 'runs/ratings')
        collect(judge, preds, articles, tok)
        judge.process()
        judge.collect = False
    with torch.inference_mode():
        nli.fill((s, c) for p in preds for s in score.split_units(
            p['generated_text'], articles[p['doc_id']]['topics']) for c in claims[p['doc_id']])
        result = score.evaluate(preds, facts, list(articles.values()), tok, nli, judge, 0.5)
    if any('NLI' in r['errors'] for r in result['requests']):
        raise ValueError('NLI failed')
    return result['requests'], result['pairs']


def summarize(rows, pairs, preds):
    by_id = {r['request_id']: r for r in rows}
    costs = {p['request_id']: p for p in preds}
    scores = []
    for pair in pairs:
        a, b = [by_id[k] for k in pair['request_ids']]
        f, g, c = (mean([a['metrics'][k], b['metrics'][k]]) for k in ['FEC', 'BEC', 'Comp.'])
        h = 2 * f * g / (f + g) if f + g else 0.0
        e = pair['metrics']['EG']
        scores.append(dict(FEC=f/100, BEC=g/100, EFAS=h/100, EG=e/100, completeness=c,
                           J=0.5*h/100 + 0.3*e/100 + 0.2*c))
    out = {k: mean(s[k] for s in scores) for k in scores[0]}
    for k in ['generated', 'input', 'calls']:
        out[k] = mean(costs[r['request_id']][k] for r in rows)
    out['total'] = out['input'] + out['generated']
    out['displayed'] = mean(r['output_tokens'] for r in rows)
    out['budget_utilization'] = mean(r['output_tokens'] / r['budget_tokens'] for r in rows)
    out['over_budget'] = mean(r['output_tokens'] > r['budget_tokens'] for r in rows)
    for k in JUDGE:
        items = pairs if k in score.PAIR_METRICS else rows
        valid = [r['metrics'][k] for r in items if r['metrics'][k] is not None]
        out[k] = mean(valid) if valid else None
        out[k + '_valid'] = len(valid)
    return out


def evaluate(args, name, folder, articles, rows, facts):
    path = args.predictions or folder / (name + '.jsonl')
    preds = score.read_jsonl(path)
    bids = [args.budget] if args.budget else list(data.BUDGETS)
    wanted = [r for r in rows if r['budget_tokens'] in bids]
    preds = [p for p in preds if p['budget_tokens'] in bids]
    if len(preds) != len(wanted) or any(
            p[k] != r[k] for p, r in zip(preds, wanted) for k in PREDICTION_FIELDS):
        raise ValueError('Requests, order or split mismatch. Check --budget and --split.')
    if args.live:
        scored, pairs = live(preds, facts, articles, args.glider)
    else:
        cache = score.read_jsonl(folder / 'evidence' / (name + '.jsonl'))
        selected = {r['request_id'] for r in wanted}
        scored, pairs = replay(preds, facts, articles, [c for c in cache if c['request_id'] in selected])
    results = []
    for b in bids:
        part = lambda xs: [x for x in xs if x['budget_tokens'] == b]
        results.append(dict(method=name, budget=b, **summarize(part(scored), part(pairs), part(preds))))
    macro = {'method': name, 'budget': 'Macro'}
    for k in list(results[0])[2:]:
        values = [r[k] for r in results if r[k] is not None]
        macro[k] = sum(values) if k.endswith('_valid') else (mean(values) if values else None)
    return results + [macro]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--split', choices=['test', 'dev'], default='test')
    parser.add_argument('--method', default='all')
    parser.add_argument('--budget', type=int, choices=data.BUDGETS)
    parser.add_argument('--live', action='store_true')
    parser.add_argument('--glider', action='store_true')
    parser.add_argument('--predictions', type=Path)
    parser.add_argument('--csv', type=Path)
    args = parser.parse_args()
    folder = ROOT / 'output' / args.split
    meta = json.loads((folder / 'manifest.json').read_text())
    if args.glider and not args.live:
        parser.error('--glider requires --live')
    if args.predictions and (args.method == 'all' or not args.live):
        parser.error('New predictions require --live and a single --method')
    methods = meta['methods'] if args.method == 'all' else [args.method]
    if not set(methods) <= set(meta['methods']):
        parser.error('Expected one of ' + ', '.join(meta['methods']))
    articles, rows = requests(args.split)
    facts = score.read_jsonl(folder / 'gold.jsonl')
    if fingerprint([articles, rows, facts]) != meta['input_sha256']:
        raise ValueError('Gold labels, requests or articles changed')
    result = []
    print('Method         Budget     FEC     BEC    EFAS      EG    Comp       J   Decoded')
    for name in methods:
        records = evaluate(args, name, folder, articles, rows, facts)
        result.extend(records)
        for r in records:
            if len(methods) == 1 or r['budget'] == 'Macro':
                print(f"{name:14} {str(r['budget']):>6}", ' '.join(
                    f"{r[k]:7.4f}" for k in ['FEC', 'BEC', 'EFAS', 'EG', 'completeness', 'J']),
                    f"{r['generated']:9.2f}")
    if args.csv:
        args.csv.parent.mkdir(parents=True, exist_ok=True)
        with args.csv.open('w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=list(result[0]))
            writer.writeheader()
            writer.writerows(result)


if __name__ == '__main__':
    main()
