import argparse
from collections import Counter
import json
from pathlib import Path

import yaml

from scripts import iterative_strong as research
from scripts.score import compute_focus_swap_metrics, mean, read_jsonl


def metrics_from_rows(rows):
    focus, essential = (mean(r[key] for r in rows) for key in ("focus_coverage", "essential_coverage"))
    topics = sorted({t for r in rows for t in r["required_topic_ids"]})
    return dict(focus_coverage=focus, essential_coverage=essential,
                fas=2 * focus * essential / (focus + essential) if focus + essential else 0,
                focus_token_share=mean(r["focus_token_share"] for r in rows),
                budget_violation_rate=mean(r["budget_violated"] for r in rows),
                mean_budget_utilization=mean(r["budget_utilization"] for r in rows),
                per_topic_token_shares={t: mean(r["topic_token_shares"][t] for r in rows if t in r["topic_token_shares"])
                                        for t in topics},
                **compute_focus_swap_metrics(rows)["metrics"])


def diagnostics(records):
    ds = [r["parser_diagnostics"] for r in records]
    required = sum(len(r["required_topic_ids"]) for r in records)
    lengths = [r["generation_metadata"]["actual_output_tokens"] for r in records]
    return dict(requests=len(records), required_bodies=required,
                structure_ok=sum(d["structure_ok"] for d in ds),
                missing=sum(len(d["missing_topic_ids"]) for d in ds),
                duplicates=sum(d["duplicate_heading_occurrences"] for d in ds),
                reordered=sum(d["out_of_order"] for d in ds),
                extras=sum(len(d["extra_headings"]) for d in ds),
                empty_bodies=sum(len(d["empty_body_topic_ids"]) for d in ds),
                parsed_bodies=sum(len(r["topic_sections"]) for r in records),
                sentence_complete=sum(sum(d["section_sentence_complete"].values()) for d in ds),
                sentence_complete_rate=sum(sum(d["section_sentence_complete"].values()) for d in ds) / required,
                repeated_body_lines=sum(d["repeated_body_line_count"] for d in ds),
                forced_heading_tokens=sum(sum(s["kind"] == "heading" for s in r["generation_metadata"].get("forced_tokens", [])) for r in records),
                deadline_punctuation=sum(sum(e["reason"] == "deadline_punctuation" for e in r["generation_metadata"].get("constraint_events", [])) for r in records),
                model_supported_periods=sum(sum(e["reason"] == "model_supported_period" for e in r["generation_metadata"].get("constraint_events", [])) for r in records),
                cap_hits=sum(r["generation_metadata"]["cap_hit"] for r in records),
                calls=sum(r["generation_metadata"]["generation_calls"] for r in records),
                lengths=lengths, length_histogram=dict(sorted(Counter(lengths).items())),
                mean_tokens=mean(lengths), min_tokens=min(lengths), max_tokens=max(lengths),
                utilization=mean(n / r["budget_tokens"] for n, r in zip(lengths, records, strict=True)),
                budget_violations=sum(n > r["budget_tokens"] for n, r in zip(lengths, records, strict=True)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", required=True, type=Path)
    parser.add_argument("--score", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        raise ValueError("Refusing to overwrite a saved summary")
    records = read_jsonl(args.predictions)
    metadata = json.loads(args.predictions.with_suffix(args.predictions.suffix + ".meta.json").read_text())
    identity = metadata["identity"]
    config = yaml.safe_load((research.PROJECT_ROOT / "configs/model.yaml").read_text())
    local, _ = research.check_model_config(config)
    tokenizer, _ = research.load_output_tokenizer(local, config)
    data_root = research.PROJECT_ROOT / "dataset/V1/M1_Data_Submission"
    articles, requests = research.load_inputs(data_root, identity["split"])
    requests = [r for r in requests if r["request_id"] in identity["selected_request_ids"]]
    assert metadata["status"] == "complete" and len(records) == len(requests)
    assert all(n == 2 for n in Counter(r["pair_id"] for r in records).values())
    research.validate_records(records, requests, articles, tokenizer, identity["experiment"], metadata["run_fingerprint"])
    result = dict(prediction_sha256=research.digest(args.predictions.read_bytes()),
                  diagnostics=diagnostics(records), by_budget={})
    for budget in (150, 250):
        subset = [r for r in records if r["budget_tokens"] == budget]
        if subset:
            result["by_budget"][str(budget)] = dict(diagnostics=diagnostics(subset))
    if args.score:
        score = json.loads(args.score.read_text())
        assert [r["request_id"] for r in score["requests"]] == [r["request_id"] for r in records]
        result.update(metrics=score["metrics"], pairs=score["pairs"], score_sha256=research.digest(args.score.read_bytes()))
        for budget, item in result["by_budget"].items():
            item["metrics"] = metrics_from_rows([r for r in score["requests"] if r["budget_tokens"] == int(budget)])
    d = result["diagnostics"]
    result["hard_gates"] = dict(H1=d["budget_violations"] == 0,
                                 H2=d["structure_ok"] == len(records),
                                 H3_nonempty=d["parsed_bodies"] == d["required_bodies"] and d["empty_bodies"] == 0,
                                 H4=d["calls"] == len(records),
                                 H5="requires source/code/hash audit and tests", H6="requires policy inspection")
    research.write_metadata(args.output, result)
    print(json.dumps({k: v for k, v in result.items() if k not in ("pairs", "by_budget")}, indent=2))


if __name__ == "__main__":
    main()
