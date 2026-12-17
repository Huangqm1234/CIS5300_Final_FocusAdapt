import argparse
from collections import Counter, defaultdict
from datetime import datetime
import hashlib
import json
from pathlib import Path
import sys

PROJECT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PROJECT))
import yaml
from scripts import simple_baseline as baseline
from scripts.score import load_output_tokenizer, read_jsonl, validate_inputs


def mean(rows, key):
    values = [r[key] for r in rows if r[key] is not None]
    return sum(values) / len(values) if values else None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", required=True, type=Path)
    parser.add_argument("--split", required=True, choices=("dev", "test"))
    parser.add_argument("--max-pairs", type=int)
    parser.add_argument("--score", type=Path)
    args = parser.parse_args()
    config = yaml.safe_load((PROJECT / "configs/model.yaml").read_text())
    local, _ = baseline.check_model_config(config)
    tokenizer, _ = load_output_tokenizer(local, config)
    articles, requests = baseline.load_inputs(PROJECT / "dataset/V1/M1_Data_Submission", args.split)
    requests = baseline.select_pairs(requests, args.max_pairs)
    predictions = read_jsonl(args.predictions)
    validate_inputs(predictions, [])
    assert [r["request_id"] for r in predictions] == [r["request_id"] for r in requests]
    identity, fingerprint = baseline.run_identity(config, args.split, PROJECT / "dataset/V1/M1_Data_Submission",
                                                  requests, args.predictions, "strict")
    _, metadata, _ = baseline.prepare_output(args.predictions, identity, fingerprint,
                                              requests, articles, tokenizer, True)
    assert metadata["status"] == "complete" and metadata["completed_requests"] == len(requests)
    counts, pairs = [], defaultdict(list)
    for row in predictions:
        count = len(tokenizer.encode(row["generated_text"], add_special_tokens=False))
        assert count == row["generation_metadata"]["actual_output_tokens"] <= row["budget_tokens"]
        assert row["generated_text"] == "\n\n".join(row["topic_sections"].values())
        counts.append(count)
        pairs[row["pair_id"]].append(row)
    for rows in pairs.values():
        assert len(rows) == 2
        vectors = [[d["target_tokens"] for d in r["generation_metadata"]["topics"].values()] for r in rows]
        assert vectors[0] == vectors[1] and sum(vectors[0]) == rows[0]["budget_tokens"]
    details = [d for r in predictions for d in r["generation_metadata"]["topics"].values()]
    result = {
        "status": "passed", "mode": "strict", "requests": len(predictions), "pairs": len(pairs),
        "requests_by_budget": dict(Counter(r["budget_tokens"] for r in predictions)),
        "budget_violations": 0, "required_sections": len(details),
        "cap_hits": sum(d["cap_hit"] for d in details),
        "empty_bodies": sum(d["empty_body"] for d in details),
        "duplicated_headings": sum(d["duplicated_heading"] for d in details),
        "sentence_complete": sum(d["sentence_complete"] for d in details),
        "incomplete_sentences": sum(d["incomplete_sentence"] for d in details),
        "finish_reasons": dict(Counter(d["finish_reason"] for d in details)),
        "output_tokens": {"min": min(counts), "max": max(counts), "mean": sum(counts) / len(counts),
                          "all": counts},
        "per_request": [{"request_id": r["request_id"], "focus_topic_id": r["focus_topic_id"],
                         "budget_tokens": r["budget_tokens"], "actual_output_tokens": n}
                        for r, n in zip(predictions, counts, strict=True)],
        "same_equal_allocation_within_pairs": True, "raw_token_ids_and_displayed_sections_match": True,
        "model_prompt_code_tokenizer_match_current_files": True,
        "prediction_sha256": hashlib.sha256(args.predictions.read_bytes()).hexdigest(),
        "generation": {
            "inference_seconds": sum(d["inference_seconds"] for d in details),
            "application_seconds": sum((datetime.fromisoformat(a["finished_at_utc"]) - datetime.fromisoformat(a["started_at_utc"])).total_seconds() for a in metadata["attempts"]),
            "job_ids": [a["environment"]["slurm_job_id"] for a in metadata["attempts"]],
            "devices": [a["environment"]["gpus"][0]["name"] for a in metadata["attempts"]],
            "dtype": metadata["attempts"][-1]["dtype"],
        },
        "by_budget": {},
    }
    for budget in (150, 250):
        rows = [r for r in predictions if r["budget_tokens"] == budget]
        if rows:
            lengths = [r["generation_metadata"]["actual_output_tokens"] for r in rows]
            result["by_budget"][str(budget)] = {
                "requests": len(rows), "pairs": len(rows) // 2,
                "min_output_tokens": min(lengths), "max_output_tokens": max(lengths),
                "mean_output_tokens": sum(lengths) / len(lengths),
                "mean_budget_utilization": sum(lengths) / len(lengths) / budget,
            }
    if args.score:
        score = json.loads(args.score.read_text())
        assert [r["request_id"] for r in score["requests"]] == [r["request_id"] for r in requests]
        assert Path(score["run"]["predictions"]).resolve() == args.predictions.resolve()
        assert Path(score["run"]["gold_facts"]).resolve() == PROJECT / f"dataset/V1/M1_Data_Submission/{args.split}/facts.jsonl"
        assert score["metrics"]["budget_violation_rate"] == 0
        for row, count in zip(score["requests"], counts, strict=True):
            assert row["output_tokens"] == count
        result.update(metrics=score["metrics"], warnings=score["warnings"], nli=score["run"]["nli"])
        for budget, stats in result["by_budget"].items():
            rows = [r for r in score["requests"] if r["budget_tokens"] == int(budget)]
            focus, essential = mean(rows, "focus_coverage"), mean(rows, "essential_coverage")
            stats.update(score["metrics"]["focus_swap_by_budget"][budget])
            stats.update(focus_coverage=focus, essential_coverage=essential,
                         fas=2 * focus * essential / (focus + essential) if focus + essential else 0,
                         focus_token_share=mean(rows, "focus_token_share"), budget_violation_rate=0)
    path = args.predictions.with_name(args.predictions.stem.replace("_predictions", "") + "_validation.json")
    path.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({key: value for key, value in result.items() if key not in ("per_request", "metrics")}, indent=2))


if __name__ == "__main__":
    main()
