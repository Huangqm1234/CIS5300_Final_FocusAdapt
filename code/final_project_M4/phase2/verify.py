import csv
from statistics import mean
from math import isclose
from tokenizers import Tokenizer
from phase15.selection import pair_scores, aggregate
from .common import (OUT, P1, P15, CFG, ARMS, aligned, read, score, cache_id,
                     train_dir, dataset, audit_inputs, write_metadata)
from m4.core import digest
from .prompts import messages, rank, normalized, invalid, meta, SEEDS


def require(ok, explanation):
    if not ok:
        raise ValueError(explanation)


def table(name, rows):
    with (OUT/name).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def check(rows, report, m, pairs, tok, articles):
    recomputed = pair_scores(rows, report)
    require(pairs == recomputed, "Mismatch in pair metrics")
    for k, v in aggregate(pairs, rows).items():
        require(isclose(m[k], v), f"Mismatch {k}")
    require(isclose(m["budget_utilization"], report["metrics"]["BU"]/100), "Budget use")
    require(m["cap_hits"] == sum(r["generation_metadata"]["finish_reason"]=="cap" for r in rows),
            "Cap hits")
    require(isclose(m["input_tokens"], mean(
        r["generation_metadata"]["input_tokens"]+r.get("planning_metadata",{}).get("input_tokens",0)
        for r in rows)), "Input counts")
    for pred, result in zip(rows, report["requests"], strict=True):
        gen = pred["generation_metadata"]
        ids = gen["generated_token_ids"]
        require(len(ids) == gen["generated_tokens"] <= gen["generation_cap"] == 297, "Decode cap")
        require(not gen["enable_thinking"] and tok.decode(ids) == result["generated_text"], "Decoded text")
        require(result["output_tokens"] == len(tok.encode(pred["generated_text"], add_special_tokens=False).ids)
                <= 300, "Displayed length")
        if pred["method"] == "hard":
            require("planning_metadata" not in pred, "Online planning")
        focus = result["focus_topic_id"]
        facts = result["facts"]
        for key, equal in (("FEC", True), ("BEC", False)):
            subset = [f for f in facts if (f["topic_id"] == focus) == equal]
            require(isclose(score.essential_coverage(subset), result["metrics"][key]), key)
        passed, _ = score.structural_completeness(pred["generated_text"], articles[pred["doc_id"]]["topics"])
        require(passed == result["metrics"]["Comp."], "Completeness")
    members = {r["request_id"]: r for r in report["requests"]}
    for p in report["pairs"]:
        a,b = [members[k] for k in p["request_ids"]]
        x,y = a["focus_topic_id"],b["focus_topic_id"]
        def coverage(row, topic):
            return score.essential_coverage([f for f in row["facts"] if f["topic_id"] == topic])
        gain = (coverage(a,x)-coverage(b,x)+coverage(b,y)-coverage(a,y))/200
        require(isclose(gain, pairs[p["pair_id"]]["EG"], abs_tol=1e-10), "Signed EG")


def check_template(rows, articles, strategy, tokenizer):
    from m4.generate import render
    for r in rows:
        conversation = messages(articles[r["doc_id"]], r, strategy)
        prompt = render(tokenizer, conversation)
        metadata = r["generation_metadata"]
        require(digest(prompt.encode()) == metadata["prompt_sha256"], "Unexpected template")
        require(len(tokenizer.encode(prompt, add_special_tokens=False)) == metadata["input_tokens"],
                "Input tokens")


def audit_search(articles, train, tok, partial=False, template_tokenizer=None):
    candidates, evolution, seen_ids, totals = [], [], set(), []
    for arm in ARMS:
        history = read(OUT/"seeds.json")
        require([x["prompt"] for x in history] == SEEDS, "Initial pool")
        seen = {normalized(s) for s in SEEDS}
        evolution.append(dict(arm=arm, iteration=0, batch_mean=mean(r["metrics"]["J"] for r in history),
                              batch_best=rank(history)[0]["metrics"]["J"], best_J=rank(history)[0]["metrics"]["J"],
                              best_id=rank(history)[0]["id"], rejected=0, optimizer_input=0, optimizer_output=0,
                              generator_input=0, generator_output=0))
        for it in range(1, CFG["iterations"]+1):
            folder = OUT / arm / str(it)
            if partial and not (folder/"round.json").exists():
                break
            r = read(folder/"round.json")
            proposals = read(folder/"optimizer.json")
            require(proposals["input"] == meta(arm, history), "Optimizer history mismatch")
            samples = proposals["samples"]
            require(all(len(s["generated_token_ids"]) == s["generated_tokens"] for s in samples), "Sample count")
            require([s["prompt"] for s in samples if not s["rejected"]] ==
                    [item["prompt"] for item in r["candidates"]], "Proposal mismatch")
            require(len(r["candidates"]) == CFG["candidates"] == 4, "Candidate count")
            require(sum(s["generated_tokens"] for s in samples) == r["optimizer_generated_tokens"], "Sampling")
            require(sum(s.get("input_tokens",proposals["input_tokens"]) for s in samples) == r["optimizer_input_tokens"], "Meta prompt tokens")
            for i, item in enumerate(r["candidates"], 1):
                text = item["prompt"]
                length = len(tok.encode(text, add_special_tokens=False).ids)
                require(length == item["instruction_tokens"] and not invalid(
                    text, length, seen, [articles[q["doc_id"]]["title"] for q in train]), "Rejected or duplicate")
                seen.add(normalized(text))
                m = item["metrics"]
                candidates.append(dict(arm=arm, iteration=it, candidate=i, id=item["id"], prompt=text,
                                       instruction_tokens=length, **m))
            history.extend(r["candidates"])
            require(rank(history)[0] == r["best"], "Best prompt not selected on train")
            batch = [item["metrics"] for item in r["candidates"]]
            evolution.append(dict(arm=arm, iteration=it, batch_mean=mean(m["J"] for m in batch),
                                  batch_best=max(m["J"] for m in batch), best_J=r["best"]["metrics"]["J"],
                                  best_id=r["best"]["id"], rejected=r["rejected"],
                                  optimizer_input=r["optimizer_input_tokens"],
                                  optimizer_output=r["optimizer_generated_tokens"],
                                  generator_input=sum(m["input_tokens"]*len(train) for m in batch),
                                  generator_output=sum(m["generated_tokens"]*len(train) for m in batch)))
        for item in history:
            key = item["id"]
            require(key == cache_id(item["prompt"]), "Cache identity")
            if key in seen_ids:
                continue
            seen_ids.add(key)
            path = train_dir(item["prompt"])
            require(read(path/"result.json") == item, "History differs from cached record")
            preds = aligned(score.read_jsonl(path/"predictions.jsonl"), train)
            report = read(path/"scores.json")
            check(preds, report, item["metrics"], item["pairs"], tok, articles)
            if template_tokenizer is not None:
                from .evaluation import diagnostics
                check_template(preds, articles, item["prompt"], template_tokenizer)
                require(item["feedback"] == diagnostics(preds, report, item["pairs"]), "Wrong training errors")
        if not partial:
            winner = rank(history)[0]
            require(read(OUT/"locked.json")["winners"][arm] == winner == read(OUT/arm/"best.json"),
                    "Final training selection")
            require((OUT/arm/"best.txt").read_text().strip() == winner["prompt"], "Text export")
            totals.append(dict(arm=arm, **{k: sum(row[k] for row in evolution if row["arm"]==arm)
                                          for k in ("rejected", "optimizer_input","optimizer_output",
                                                    "generator_input","generator_output")}))
    if not partial:
        table("candidates.csv", candidates)
        table("convergence.csv", evolution)
        table("search_cost.csv", totals)
    return len(candidates), len(seen_ids)


def main():
    articles, train, val = dataset()
    audit_inputs()
    tok = Tokenizer.from_file(str(P1.parent/"models/Qwen3-4B/tokenizer.json"))
    from transformers import AutoTokenizer
    template_tokenizer = AutoTokenizer.from_pretrained(P1.parent/"models/Qwen3-4B", local_files_only=True)
    n, unique = audit_search(articles, train, tok, template_tokenizer=template_tokenizer)
    require(n == 60, "Expected 60 accepted candidates")
    comparison = read(OUT/"summary.json")["comparison"]
    paths = {"Strong V1": OUT/"validation/strong_v1", "Strong V2": P1/"strong_v2",
             "M3": P1/"m3", "E0": P1/"soft_0", "E1": P1/"soft_5", "E3": P15/"E3", "E4": P15/"E4"}
    paths.update({k: OUT/"validation"/comparison[k]["id"] for k in ("H0", *ARMS)})
    require(set(comparison)==set(paths), "Missing method")
    results, pairs = [], []
    for name, path in paths.items():
        predictions, scores = ((path/"predictions.jsonl", path/"scores.json") if path.is_dir() else
                               (path.with_suffix(".jsonl"),path.with_suffix(".scores.json")))
        item = comparison[name]
        if name.startswith("H"):
            require(predictions.stat().st_mtime_ns >= read(OUT/"locked.json")["locked_ns"], "Validation leaked")
            ref = (rank(read(OUT/"seeds.json"))[0] if name=="H0" else read(OUT/name/"best.json"))
            require(item["id"] == ref["id"] and item["train_J"] == ref["metrics"]["J"], "Wrong winner")
        m = item["metrics"]
        rows = aligned(score.read_jsonl(predictions), val)
        check(rows, read(scores), m, item["pairs"], tok, articles)
        if name.startswith("H"):
            check_template(rows, articles, ref["prompt"], template_tokenizer)
        results.append(dict(method=name, train_J=item.get("train_J"), **m,
                            train_minus_val=item["train_J"]-m["J"] if "train_J" in item else None))
        pairs.extend(dict(method=name, pair_id=k, **v) for k,v in item["pairs"].items())
    from .analysis import sampling_audit, comparisons, export_winners
    sampling_audit(table)
    comparisons(table, comparison)
    export_winners()
    table("comparison.csv", results)
    table("validation_pairs.csv", pairs)
    write_metadata(OUT/"verification.json", dict(candidates=n, unique_including_seeds=unique,
                   requests_per_candidate=len(train), validation_methods=len(paths),
                   validation_requests=len(val), passed=True))
    print("Verified", n, "search candidates and", len(paths), "comparisons")


if __name__ == "__main__":
    main()
