import argparse
import json
from pathlib import Path

from src.score import METRIC_ORDER


def comparison_key(result):
    run = result["run"]
    return {
        "requests": sorted((r["request_id"], r["focus_topic_id"], r["budget_tokens"])
                           for r in result["requests"]),
        "evaluation": {k: run[k] for k in (
            "threshold", "nli", "glider", "tokenizer", "rubrics", "criteria", "implementation_sha256")},
        "batching": result.get("judge_execution"),
        "data": {k: v for k, v in run["input_sha256"].items()
                 if k.startswith(("facts.jsonl:", "articles.jsonl:"))},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scores", type=Path, nargs="+")
    args = parser.parse_args()
    results = [json.loads(path.read_text()) for path in args.scores]
    if any(comparison_key(result) != comparison_key(results[0]) for result in results[1:]):
        parser.error("Requests, source data, or evaluation settings differ")
    print("| Run | " + " | ".join(METRIC_ORDER) + " |")
    print("|---|" + "---|" * len(METRIC_ORDER))
    for path, result in zip(args.scores, results):
        cells = []
        for metric in METRIC_ORDER:
            value = result["metrics"][metric]
            if metric == "Comp.":
                cells.append(f"{value['passed']}/{value['total']}")
            else:
                sample = result["eligibility"][metric]
                rendered = "N/A" if value is None else f"{value:.2f}"
                cells.append(f"{rendered} ({sample['valid']}/{sample['total']})")
        print(f"| {path.parent.name}/{path.stem} | " + " | ".join(cells) + " |")
    print("\nParentheses show valid/total samples. FEC/BEC/BU: %; TG/EG: pp. "
          "Missing judgments are excluded, not counted as zero.")


if __name__ == "__main__":
    main()
