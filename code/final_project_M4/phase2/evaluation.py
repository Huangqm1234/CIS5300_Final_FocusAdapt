from statistics import mean
from final_project_M3.src.common import PREDICTION_FIELDS, digest
from final_project_M3.src.token_budget import check_completion
from final_project_M3.src.strong_baseline import generation_cap
from phase15.selection import pair_scores, aggregate
from m4.generate import render
from .common import aligned, read, save_rows, score
from .prompts import messages


def tokens(tok, text):
    return tok.encode(text, add_special_tokens=False)


def prepare_prefix(decoder, articles, requests):
    tok = decoder.engine.tokenizer
    texts = [render(tok, messages(articles[r["doc_id"]], r, "")) for r in requests]
    decoder.cache_prefixes([tokens(tok, t.split("Writing strategy:\n")[-2])[:-2] for t in texts])


def generate(decoder, articles, requests, strategies):
    
    tok = decoder.engine.tokenizer
    texts = [render(tok, messages(articles[r["doc_id"]], r, p)) for p in strategies for r in requests]
    ids = [tokens(tok, t) for t in texts]
    cap = generation_cap(requests[0]["budget_tokens"])
    output = decoder.generate(ids, cap)
    groups = []
    for i, p in enumerate(strategies):
        rows = []
        for j, r in enumerate(requests):
            k = i*len(requests)+j
            gen = output[k]
            raw = tok.decode(gen, skip_special_tokens=False)
            if "<think>" in raw or "</think>" in raw:
                raise ValueError("Thinking in greedy summary")
            text = tok.decode(gen, skip_special_tokens=True)
            size = check_completion(tok, text, r["budget_tokens"], [], r["request_id"])
            meta = dict(input_tokens=len(ids[k]), generated_tokens=len(gen), generated_token_ids=gen,
                        enable_thinking=False, generation_cap=cap, output_tokens=size,
                        prompt_sha256=digest(texts[k].encode()),
                        finish_reason="eos" if gen[-1] in decoder.eos else "cap")
            rows.append(dict({k: r[k] for k in PREDICTION_FIELDS}, method="hard", generated_text=text,
                             generation_metadata=meta))
        groups.append(rows)
    return groups


def diagnostics(rows, scores, pairs):
    
    entries = []
    for i, (r, p) in enumerate(zip(scores["requests"], rows, strict=True)):
        structure = r["structure"]
        where = r["required_topic_ids"]
        focus = r["focus_topic_id"]
        missed = [f for f in r["facts"] if f["is_essential"] and not f["covered"]]
        nf = sum(f["topic_id"] == focus for f in missed)
        missing = [str(where.index(t)+1) for t in structure["missing_topic_ids"]]
        issue = [f"case {i+1}, focus section {where.index(focus)+1}",
                 f"missed {nf} focus and {len(missed)-nf} background essentials"]
        if missing:
            issue.append("omitted sections " + ", ".join(missing))
        if structure["empty_body_topic_ids"]:
            issue.append("empty sections")
        if not r["metrics"]["Comp."] and not missing:
            issue.append("invalid section structure")
        if p["generation_metadata"]["finish_reason"] == "cap":
            issue.append("hit decoding cap")
        if r["metrics"]["BU"] < 60:
            issue.append("over 40% of space unused")
        if structure["repeated_body_line_count"]:
            issue.append("repeated body lines")
        entries.append((r["metrics"]["FEC"]+r["metrics"]["BEC"]+100*r["metrics"]["Comp."],
                        "; ".join(issue)))
    worst = min(pairs, key=lambda k: pairs[k]["EG"])
    idx = [i+1 for i, r in enumerate(rows) if r["pair_id"] == worst]
    flat = sum(m["EG"] <= 0 for m in pairs.values())
    return [f"{flat}/{len(pairs)} swaps showed no positive essential coverage gain. "
            f"Weakest swap cases {idx[0]} and {idx[1]}: EG {pairs[worst]['EG']:+.3f}.",
            *(e for _, e in sorted(entries)[:2])]


def measure(rows, result):
    if any(result["eligibility"][k]["missing"] for k in ("FEC", "BEC", "EG")):
        raise ValueError("Missing required scores")
    pairs = pair_scores(rows, result)
    m = aggregate(pairs, rows)
    m.update(budget_utilization=result["metrics"]["BU"]/100,
             input_tokens=mean(r["generation_metadata"]["input_tokens"]+
                               r.get("planning_metadata", {}).get("input_tokens", 0) for r in rows),
             cap_hits=sum(r["generation_metadata"]["finish_reason"] == "cap" for r in rows))
    return m, pairs


def assess(folder, requests, evaluator, training):
    rows = aligned(score.read_jsonl(folder/"predictions.jsonl"), requests)
    path = folder/"scores.json"
    if not path.exists():
        evaluator.evaluate(rows, path)
    result = read(path)
    metrics, pairs = measure(rows, result)
    package = dict(metrics=metrics, pairs=pairs)
    if training:
        package["feedback"] = diagnostics(rows, result, pairs)
    return package
