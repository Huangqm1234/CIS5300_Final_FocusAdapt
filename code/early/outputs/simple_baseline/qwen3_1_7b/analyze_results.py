from collections import Counter, defaultdict
from datetime import datetime
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parents[2]


def read(path):
    return json.loads(path.read_text())


def jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def average(rows, key):
    values = [row[key] for row in rows if row[key] is not None]
    return sum(values) / len(values) if values else None


summary = {}
for split, expected_count in (("dev", 32), ("test", 64)):
    predictions_path = ROOT / f"{split}_predictions.jsonl"
    predictions = jsonl(predictions_path)
    requests = jsonl(PROJECT / f"dataset/V1/M1_Data_Submission/{split}/requests.jsonl")
    meta = read(ROOT / f"{split}_predictions.jsonl.meta.json")
    score = read(ROOT / f"{split}_score.json")
    assert meta["status"] == "complete" and len(predictions) == len(requests) == expected_count
    assert [r["request_id"] for r in predictions] == [r["request_id"] for r in requests]
    assert [r["request_id"] for r in score["requests"]] == [r["request_id"] for r in requests]
    assert score["run"]["predictions"] == str(predictions_path)
    assert score["run"]["gold_facts"] == str(PROJECT / f"dataset/V1/M1_Data_Submission/{split}/facts.jsonl")
    pairs = defaultdict(list)
    for prediction, request in zip(predictions, requests, strict=True):
        for key in ("request_id", "pair_id", "doc_id", "focus_topic_id", "required_topic_ids", "budget_tokens"):
            assert prediction[key] == request[key]
        assert list(prediction["topic_sections"]) == request["required_topic_ids"]
        assert prediction["generated_text"] == "\n\n".join(prediction["topic_sections"].values())
        pairs[prediction["pair_id"]].append(prediction)
    assert len(pairs) == expected_count // 2 and all(len(rows) == 2 for rows in pairs.values())
    for rows in pairs.values():
        vectors = [{t: d["target_tokens"] for t, d in row["generation_metadata"]["topics"].items()} for row in rows]
        assert vectors[0] == vectors[1] and sum(vectors[0].values()) == rows[0]["budget_tokens"]
    assert meta["identity"]["implementation_sha256"] == hashlib.sha256((PROJECT / "scripts/simple_baseline.py").read_bytes()).hexdigest()
    if split == "test":
        dev = read(ROOT / "dev_predictions.jsonl.meta.json")
        for key in ("model_config", "prompt_sha256", "implementation_sha256", "tokenizer_sha256"):
            assert meta["identity"][key] == dev["identity"][key]
    details = [detail for row in predictions for detail in row["generation_metadata"]["topics"].values()]
    assert all("<think>" not in d["raw_generated_text"] and "</think>" not in d["raw_generated_text"] for d in details)
    by_budget = {}
    for budget in (150, 250):
        rows = [row for row in score["requests"] if row["budget_tokens"] == budget]
        focus, essential = average(rows, "focus_coverage"), average(rows, "essential_coverage")
        by_budget[str(budget)] = {
            **score["metrics"]["focus_swap_by_budget"][str(budget)], "requests": len(rows),
            "focus_coverage": focus, "essential_coverage": essential,
            "fas": 2 * focus * essential / (focus + essential) if focus + essential else 0,
            "focus_token_share": average(rows, "focus_token_share"),
            "budget_violation_rate": average(rows, "budget_violated"),
            "mean_budget_utilization": average(rows, "budget_utilization"),
        }
    summary[split] = {
        "status": "passed", "requests": len(predictions), "pairs": len(pairs),
        "requests_by_budget": dict(Counter(r["budget_tokens"] for r in predictions)),
        "metrics": score["metrics"], "by_budget": by_budget,
        "generation": {
            "sections": len(details), "cap_hits": sum(d["cap_hit"] for d in details),
            "empty_bodies": sum(d["empty_body"] for d in details),
            "inference_seconds": sum(d["inference_seconds"] for d in details),
            "application_seconds": sum((datetime.fromisoformat(a["finished_at_utc"]) - datetime.fromisoformat(a["started_at_utc"])).total_seconds() for a in meta["attempts"]),
            "slurm_job_ids": [a["environment"]["slurm_job_id"] for a in meta["attempts"]],
            "devices": [a["environment"]["gpus"][0]["name"] for a in meta["attempts"]],
            "dtype": meta["attempts"][-1]["dtype"],
        },
        "warnings": score["warnings"], "prediction_sha256": hashlib.sha256(predictions_path.read_bytes()).hexdigest(),
        "nli_device": score["run"]["nli"]["device"],
    }
(ROOT / "results_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
print(json.dumps({split: {key: value for key, value in result.items() if key != "metrics"} for split, result in summary.items()}, indent=2))
