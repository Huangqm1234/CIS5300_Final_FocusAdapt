import argparse
from collections import defaultdict
import json
from pathlib import Path
import random

from scripts.research_summary import metrics_from_rows
from scripts.score import mean
from scripts.simple_baseline import digest, write_metadata

KEYS = ("focus_coverage", "essential_coverage", "focus_swap_token_share_gain",
        "focus_swap_fact_coverage_gain", "budget_violation_rate", "fas",
        "focus_token_share", "mean_budget_utilization")


def clustered_metrics(score, documents):
    rows, pairs = defaultdict(list), defaultdict(list)
    for row in score["requests"]:
        rows[row["doc_id"]].append(row)
    for pair in score["pairs"]:
        pairs[pair["doc_id"]].append(pair)
    selected = [row for doc in documents for row in rows[doc]]
    selected_pairs = [pair for doc in documents for pair in pairs[doc]]
    focus, essential = (mean(r[key] for r in selected) for key in ("focus_coverage", "essential_coverage"))
    return dict(focus_coverage=focus, essential_coverage=essential,
                fas=2 * focus * essential / (focus + essential) if focus + essential else 0,
                focus_swap_token_share_gain=mean(p["focus_swap_token_share_gain"] for p in selected_pairs),
                focus_swap_fact_coverage_gain=mean(p["focus_swap_fact_coverage_gain"] for p in selected_pairs),
                budget_violation_rate=mean(r["budget_violated"] for r in selected),
                focus_token_share=mean(r["focus_token_share"] for r in selected),
                mean_budget_utilization=mean(r["budget_utilization"] for r in selected))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--comparator", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise ValueError("Comparison exists; never overwrite an experiment artifact")
    candidate, baseline = (json.loads(p.read_text()) for p in (args.candidate, args.comparator))
    assert {r["request_id"] for r in candidate["requests"]} == {r["request_id"] for r in baseline["requests"]}
    documents = sorted({r["doc_id"] for r in candidate["requests"]})
    for score in (candidate, baseline):
        recalculated = clustered_metrics(score, documents)
        assert all(abs(recalculated[k] - score["metrics"][k]) < 1e-12 for k in KEYS)
    result = dict(candidate=str(args.candidate), comparator=str(args.comparator),
                  sha256={str(p): digest(p.read_bytes()) for p in (args.candidate, args.comparator)},
                  metrics={k: dict(candidate=candidate["metrics"][k], baseline=baseline["metrics"][k],
                                   delta=candidate["metrics"][k] - baseline["metrics"][k]) for k in KEYS},
                  per_topic_token_shares={"candidate": candidate["metrics"]["per_topic_token_shares"],
                                          "baseline": baseline["metrics"]["per_topic_token_shares"]},
                  by_budget={}, pairs=[], articles=[])
    for budget in (150, 250):
        a, b = (metrics_from_rows([r for r in s["requests"] if r["budget_tokens"] == budget]) for s in (candidate, baseline))
        result["by_budget"][str(budget)] = {k: dict(candidate=a[k], baseline=b[k], delta=a[k] - b[k]) for k in KEYS}
    bp = {p["pair_id"]: p for p in baseline["pairs"]}
    for pair in candidate["pairs"]:
        result["pairs"].append(dict(pair_id=pair["pair_id"], doc_id=pair["doc_id"], budget=pair["budget_tokens"],
                                    candidate=pair, baseline=bp[pair["pair_id"]],
                                    deltas={k: pair[k] - bp[pair["pair_id"]][k] for k in
                                            ("focus_swap_token_share_gain", "focus_swap_fact_coverage_gain")}))
    for doc in documents:
        a, b = (clustered_metrics(s, [doc]) for s in (candidate, baseline))
        result["articles"].append(dict(doc_id=doc, candidate=a, baseline=b, deltas={k: a[k] - b[k] for k in KEYS}))
    randomizer = random.Random(5300)
    draws = {k: [] for k in KEYS}
    for _ in range(5000):
        chosen = randomizer.choices(documents, k=len(documents))
        a, b = (clustered_metrics(s, chosen) for s in (candidate, baseline))
        for key in KEYS:
            draws[key].append(a[key] - b[key])
    result["uncertainty"] = dict(method="paired article-cluster percentile bootstrap, 5000 resamples, seed 5300",
                                 clusters=len(documents),
                                 caveat="Exploratory intervals with only 8 Dev articles; no significance claim. NLI calibration error and adaptive Dev selection are not captured.",
                                 delta_95_percent_intervals={k: [sorted(v)[124], sorted(v)[4874]] for k, v in draws.items()})
    write_metadata(args.output, result)
    print(json.dumps(result["metrics"], indent=2))


if __name__ == "__main__":
    main()
