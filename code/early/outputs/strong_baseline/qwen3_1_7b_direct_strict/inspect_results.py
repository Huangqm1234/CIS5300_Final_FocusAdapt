import argparse
from collections import Counter
from datetime import datetime
import hashlib
import json
from pathlib import Path
import sys

PROJECT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PROJECT))
import yaml
from scripts import strong_baseline as strong
from scripts.score import load_output_tokenizer, read_jsonl, validate_inputs

METRICS = ("focus_coverage", "essential_coverage", "focus_swap_token_share_gain",
           "focus_swap_fact_coverage_gain", "budget_violation_rate", "fas",
           "focus_token_share", "mean_budget_utilization")


def average(values):
    values = [v for v in values if v is not None]
    return sum(values) / len(values) if values else None


def distribution(values):
    return {"min": min(values), "max": max(values), "mean": average(values),
            "histogram": dict(sorted(Counter(values).items())), "all": values}


def summarize_score(score, budget):
    rows = [r for r in score["requests"] if r["budget_tokens"] == budget]
    focus, essential = (average(r[key] for r in rows) for key in ("focus_coverage", "essential_coverage"))
    defined = focus is not None and essential is not None
    topics = sorted({t for r in rows for t in r["required_topic_ids"]})
    return {
        **score["metrics"]["focus_swap_by_budget"][str(budget)], "requests": len(rows),
        "focus_coverage": focus, "essential_coverage": essential,
        "fas": 2 * focus * essential / (focus + essential) if defined and focus + essential else 0,
        "fas_defined": defined, "focus_token_share": average(r["focus_token_share"] for r in rows),
        "budget_violation_rate": average(r["budget_violated"] for r in rows),
        "mean_budget_utilization": average(r["budget_utilization"] for r in rows),
        "per_topic_token_shares": {t: average(r["topic_token_shares"][t] for r in rows if t in r["topic_token_shares"])
                                   for t in topics},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("dev", "test"), required=True)
    parser.add_argument("--predictions", required=True, type=Path)
    parser.add_argument("--max-pairs", type=int)
    parser.add_argument("--score", type=Path)
    args = parser.parse_args()
    config = yaml.safe_load((PROJECT / "configs/model.yaml").read_text())
    local, _ = strong.check_model_config(config)
    tokenizer, _ = load_output_tokenizer(local, config)
    data = PROJECT / "dataset/V1/M1_Data_Submission"
    articles, requests = strong.load_inputs(data, args.split)
    requests = strong.select_pairs(requests, args.max_pairs)
    identity, fingerprint = strong.run_identity(config, args.split, data, requests, args.predictions)
    predictions, metadata, _ = strong.prepare_output(args.predictions, identity, fingerprint, requests, articles, tokenizer, True)
    validate_inputs(predictions, [])
    assert metadata["status"] == "complete" and metadata["completed_requests"] == len(requests)
    assert [r["request_id"] for r in predictions] == [r["request_id"] for r in requests]
    assert all(count == 2 for count in Counter(r["pair_id"] for r in predictions).values())
    lengths = [len(tokenizer.encode(r["generated_text"], add_special_tokens=False)) for r in predictions]
    assert all(n <= r["budget_tokens"] for n, r in zip(lengths, predictions, strict=True))
    audits = [r["generation_metadata"] for r in predictions]
    diagnostics = [r["parser_diagnostics"] for r in predictions]
    result = {
        "status": "passed_budget_schema_and_provenance", "requests": len(predictions),
        "pairs": len({r["pair_id"] for r in predictions}), "budget_violations": 0,
        "generation_calls": sum(a["generation_calls"] for a in audits),
        "required_topic_instances": sum(len(r["required_topic_ids"]) for r in predictions),
        "parsed_topic_instances": sum(len(r["topic_sections"]) for r in predictions),
        "missing_heading_instances": sum(len(d["missing_topic_ids"]) for d in diagnostics),
        "unparseable_topic_instances": sum(len(d["unparseable_topic_ids"]) for d in diagnostics),
        "unscored_topic_instances": sum(len(d["unscored_topic_ids"]) for d in diagnostics),
        "requests_with_missing_headings": sum(bool(d["missing_topic_ids"]) for d in diagnostics),
        "duplicate_heading_instances": sum(d["duplicate_heading_occurrences"] for d in diagnostics),
        "out_of_order_requests": sum(d["out_of_order"] for d in diagnostics),
        "extra_heading_instances": sum(len(d["extra_headings"]) for d in diagnostics),
        "requests_with_unassigned_text": sum(any(s["text"].strip() for s in d["unassigned_text"]) for d in diagnostics),
        "unassigned_characters": sum(len(s["text"]) for d in diagnostics for s in d["unassigned_text"]),
        "empty_body_instances": sum(len(d["empty_body_topic_ids"]) for d in diagnostics),
        "empty_answers": sum(a["empty_answer"] for a in audits),
        "canonical_structure_ok_requests": sum(d["structure_ok"] for d in diagnostics),
        "repeated_body_lines": sum(d["repeated_body_line_count"] for d in diagnostics),
        "sentence_complete_responses": sum(a["sentence_complete"] for a in audits),
        "incomplete_responses": sum(a["incomplete_sentence"] for a in audits),
        "unfinished_parsed_sections": sum(not done and t not in d["empty_body_topic_ids"]
                                          for d in diagnostics for t, done in d["section_sentence_complete"].items()),
        "cap_hit_responses": sum(a["cap_hit"] for a in audits),
        "finish_reasons": dict(Counter(a["finish_reason"] for a in audits)),
        "displayed_tokens": distribution(lengths),
        "input_tokens": distribution([a["input_tokens"] for a in audits]),
        "generated_tokens": distribution([a["generated_tokens"] for a in audits]),
        "prediction_sha256": hashlib.sha256(args.predictions.read_bytes()).hexdigest(),
        "raw_token_text_parser_roundtrip_passed": True,
        "generation": {
            "inference_seconds": sum(a["inference_seconds"] for a in audits),
            "application_seconds": sum((datetime.fromisoformat(a["finished_at_utc"]) - datetime.fromisoformat(a["started_at_utc"])).total_seconds() for a in metadata["attempts"]),
            "job_ids": [a["environment"]["slurm_job_id"] for a in metadata["attempts"]],
            "devices": [a["environment"]["gpus"][0]["name"] for a in metadata["attempts"]],
            "dtype": metadata["attempts"][-1]["dtype"],
        },
        "per_request": [{"request_id": r["request_id"], "budget_tokens": r["budget_tokens"],
                         "actual_output_tokens": n, "input_tokens": r["generation_metadata"]["input_tokens"],
                         "generated_tokens": r["generation_metadata"]["generated_tokens"],
                         "parsed_topics": list(r["topic_sections"]), "unscored_topics": r["parser_diagnostics"]["unscored_topic_ids"]}
                        for r, n in zip(predictions, lengths, strict=True)],
        "by_budget": {},
    }
    assert result["generation_calls"] == len(predictions)
    for budget in (150, 250):
        rows = [r for r in predictions if r["budget_tokens"] == budget]
        if rows:
            result["by_budget"][str(budget)] = {
                "requests": len(rows), "pairs": len(rows) // 2,
                "displayed_tokens": distribution([r["generation_metadata"]["actual_output_tokens"] for r in rows]),
                "unscored_topic_instances": sum(len(r["parser_diagnostics"]["unscored_topic_ids"]) for r in rows),
            }
    if args.score:
        score = json.loads(args.score.read_text())
        assert [r["request_id"] for r in score["requests"]] == [r["request_id"] for r in requests]
        assert [r["output_tokens"] for r in score["requests"]] == lengths
        assert Path(score["run"]["predictions"]).resolve() == args.predictions.resolve()
        assert Path(score["run"]["gold_facts"]).resolve() == data / args.split / "facts.jsonl"
        assert score["metrics"]["budget_violation_rate"] == 0
        result.update(metrics=score["metrics"], warnings=score["warnings"], nli=score["run"]["nli"])
        for budget in result["by_budget"]:
            result["by_budget"][budget].update(summarize_score(score, int(budget)))
        simple_root = PROJECT / "outputs/simple_baseline/qwen3_1_7b_strict"
        simple_path = simple_root / f"{args.split}_score.json"
        simple = json.loads(simple_path.read_text())
        simple_identity = json.loads((simple_root / f"{args.split}_predictions.jsonl.meta.json").read_text())["identity"]
        for key in ("model_config", "model_revision", "tokenizer_sha256", "input_sha256", "selected_request_ids"):
            assert identity[key] == simple_identity[key], key
        assert [r["request_id"] for r in simple["requests"]] == [r["request_id"] for r in requests]
        result["strict_simple_comparison"] = {
            "source": str(simple_path), "score_sha256": hashlib.sha256(simple_path.read_bytes()).hexdigest(),
            "same_model_tokenizer_decoding_source_requests_and_budget": True,
            "simple_metrics": simple["metrics"],
            "strong_minus_simple": {key: score["metrics"][key] - simple["metrics"][key]
                                     if score["metrics"][key] is not None and simple["metrics"][key] is not None else None
                                     for key in METRICS},
            "per_topic_share_deltas": {topic: share - simple["metrics"]["per_topic_token_shares"][topic]
                                        if share is not None and simple["metrics"]["per_topic_token_shares"][topic] is not None else None
                                        for topic, share in score["metrics"]["per_topic_token_shares"].items()},
        }
    path = args.predictions.with_name(args.predictions.stem.replace("_predictions", "") + "_validation.json")
    path.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({k: v for k, v in result.items() if k not in ("per_request", "metrics", "strict_simple_comparison")}, indent=2))


if __name__ == "__main__":
    main()
