from collections import Counter
from math import exp, isfinite
from statistics import mean

from m4.core import aligned, save_rows, write_metadata
from .common import OLD, OUT, TEACHERS, checked, inputs, read

ORDER = ("simple", "strong_v1", "strong_v2", "m3")
SCALE = 3.0


def quality(fec, bec, eg, completeness):
    if not (0 <= fec <= 1 and 0 <= bec <= 1 and -1 <= eg <= 1 and 0 <= completeness <= 1):
        raise ValueError("Invalid ratios")
    efas = 2 * fec * bec / (fec + bec) if fec + bec else 0.0
    return dict(FEC=fec, BEC=bec, EG=eg, completeness=completeness, EFAS=efas,
                J=0.5 * efas + 0.3 * eg + 0.2 * completeness)


def pair_weights(pairs):


    raw = {k: exp(SCALE * p["J"]) for k, p in pairs.items()}
    avg = mean(raw.values())
    if not isfinite(avg) or avg <= 0:
        raise ValueError("Invalid weights")
    return {k: x / avg for k, x in raw.items()}


def pair_scores(predictions, result):
    baseline = read(OLD / "teacher.scores.json")
    if any(result[k] != baseline[k] for k in ("nli", "version", "glider", "threshold")):
        raise ValueError("Inconsistent evaluation conditions")
    rows = aligned(result["requests"], predictions)
    for r, p in zip(rows, predictions, strict=True):
        if (r["generated_text"] != p["generated_text"] or r["output_tokens"] > p["budget_tokens"]
                or "NLI" in r["errors"]):
            raise ValueError("Invalid or mismatched scores")
    by_id = {r["request_id"]: r for r in rows}
    scores = {}
    for pair in result["pairs"]:
        pid = pair["pair_id"]
        a, b = [by_id[rid] for rid in pair["request_ids"]]
        if (pid in scores or not a["pair_id"] == b["pair_id"] == pid or a["doc_id"] != b["doc_id"]
                or a["focus_topic_id"] == b["focus_topic_id"]):
            raise ValueError("Invalid pair")
        fec, bec, comp = (mean(r["metrics"][k] for r in (a, b)) for k in ("FEC", "BEC", "Comp."))
        scores[pid] = quality(fec/100, bec/100, pair["metrics"]["EG"]/100, comp)
    if 2 * len(scores) != len(rows):
        raise ValueError("Missing pair scores")
    return scores


def aggregate(pairs, predictions):
    metrics = {k: mean(row[k] for row in pairs.values()) for k in next(iter(pairs.values()))}
    final = mean(r["generation_metadata"]["generated_tokens"] for r in predictions)
    plan = mean(r.get("planning_metadata", {}).get("generated_tokens", 0) for r in predictions)
    metrics.update(summary_tokens=final, planning_tokens=plan, generated_tokens=final + plan,
                   displayed_tokens=mean(r["generation_metadata"]["output_tokens"] for r in predictions))
    return metrics


def choose(candidates, pair_ids):

    return {pid: max(ORDER, key=lambda name: candidates[name][pid]["J"]) for pid in pair_ids}


def targets(articles, train):
    pools, candidates, averages = {}, {}, {}
    for name in ORDER:
        prefix = OLD / "teacher" if name == "m3" else TEACHERS / name
        pools[name] = checked(prefix.with_suffix(".jsonl"), train)
        if any(r["method"] != name for r in pools[name]):
            raise ValueError(f"Unexpected teacher: {name}")
        candidates[name] = pair_scores(pools[name], read(prefix.with_suffix(".scores.json")))
        averages[name] = aggregate(candidates[name], pools[name])
    ids = [r["pair_id"] for r in train[::2]]
    winners = choose(candidates, ids)
    selected = [pools[winners[r["pair_id"]]][i] for i, r in enumerate(train)]
    scores = {pid: candidates[name][pid] for pid, name in winners.items()}
    averages["multi"] = aggregate(scores, selected)
    counts = Counter(winners.values())
    summary = dict(metrics=averages, winners=winners, counts={k: counts[k] for k in ORDER},
                   titles={r["pair_id"]: articles[r["doc_id"]]["title"] for r in train[::2]},
                   candidates=candidates, selected=scores, tie_order=list(ORDER),
                   weights={"E2": pair_weights(candidates["m3"]), "E3": dict.fromkeys(ids, 1.0),
                            "E4": pair_weights(scores)},
                   formula="w_i = exp(3 J_i) / mean_train(exp(3 J))", scale=SCALE)
    return summary, selected


def main():
    articles, train, _ = inputs()
    summary, selected = targets(articles, train)
    save_rows(OUT / "selected.jsonl", selected)
    write_metadata(OUT / "selection.json", summary)
    print(summary["counts"])
    for name, m in summary["metrics"].items():
        print(name, {k: round(v, 4) for k, v in m.items()})


if __name__ == "__main__":
    main()
