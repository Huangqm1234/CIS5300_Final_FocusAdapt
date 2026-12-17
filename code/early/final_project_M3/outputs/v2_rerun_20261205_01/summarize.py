import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MANIFEST = json.loads((ROOT / "manifest.json").read_text())
METRICS = ("FEC", "BEC", "TG", "EG", "BU", "Comp.", "FR", "FF", "RD", "J-FG")
rows, pending, warnings = [], [], []
for task in MANIFEST["tasks"]:
    name = f"{task['method']}_{task['split']}_b{task['budget']}"
    predictions_path = ROOT / "predictions" / f"{name}.jsonl"
    scores_path = ROOT / "scores" / f"{name}.scores.json"
    if not scores_path.exists():
        pending.append(name)
        continue
    result = json.loads(scores_path.read_text())
    predictions = [json.loads(line) for line in predictions_path.read_text().splitlines()]
    metadata = json.loads(predictions_path.with_suffix(".jsonl.meta.json").read_text())
    assert metadata["status"] == "complete", name
    assert len(predictions) == len(result["requests"]) == task["expected_requests"], name
    assert {row["request_id"] for row in predictions} == {row["request_id"] for row in result["requests"]}, name
    assert result["version"] == "FocusAdapt-V2", name
    assert result["run"]["glider"]["dtype"] == "torch.float16", name
    for filename, digest in result["run"]["implementation_sha256"].items():
        assert digest == MANIFEST["scoring_code_sha256"][f"src/{filename}"], (name, filename)
    row = dict(method=task["method"], split=task["split"], budget=task["budget"],
               requests=len(predictions), pairs=len(result["pairs"]))
    for metric in METRICS:
        value = result["metrics"][metric]
        row[metric] = f"{value['passed']}/{value['total']}" if metric == "Comp." else value
    for metric, eligibility in result["eligibility"].items():
        row[f"{metric}_valid"] = eligibility["valid"]
        row[f"{metric}_missing"] = eligibility["missing"]
    row["warnings"] = len(result["warnings"])
    warnings.extend({"task": name, "message": message} for message in result["warnings"])
    rows.append(row)

status = {"complete": not pending, "completed_tasks": len(rows), "total_tasks": len(MANIFEST["tasks"]),
          "completed_requests": sum(row["requests"] for row in rows), "total_requests": MANIFEST["total_requests"],
          "pending": pending, "rows": rows, "warnings": warnings}
(ROOT / "summary.json").write_text(json.dumps(status, indent=2, ensure_ascii=False) + "\n")
if rows:
    with (ROOT / "results.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
else:
    (ROOT / "results.csv").unlink(missing_ok=True)

lines = ["# Three-baseline rerun with FocusAdapt V2", "",
         f"Completed: {len(rows)}/24 tasks, {status['completed_requests']}/576 fresh predictions scored.", "",
         "Simple = strict equal budget; V1/V2 = Pure Strong prompt variants. All runs use the pinned Qwen3-4B, "
         "BF16 and greedy decoding. GLIDER uses FP16 throughout; DeBERTa NLI uses FP32. Data and code identities are saved in manifest.json; GPU details are in logs/.", "",
         "FEC/BEC/BU are percentages; TG/EG are percentage points; FR/FF/RD are scores from 1 to 5; "
         "J-FG is a signed score difference. Comp. is the number structurally complete / number evaluated.", "",
         "GLIDER rubrics and the NLI threshold were fixed before this rerun. Human calibration of GLIDER "
         "has not been performed, so these are uncalibrated automatic evaluation results.", ""]
for split in ("dev", "test"):
    lines += [f"## {split.capitalize()}", "", "| Method | Budget | " + " | ".join(METRICS) + " |",
              "|---|---|" + "---|" * len(METRICS)]
    for row in rows:
        if row["split"] != split:
            continue
        values = ["N/A" if row[metric] is None else f"{row[metric]:.2f}" if isinstance(row[metric], (int, float))
                  else row[metric] for metric in METRICS]
        lines.append(f"| {row['method']} | {row['budget']} | " + " | ".join(values) + " |")
    lines.append("")
lines += ["## Missing evaluations", "",
          "Missing values are never replaced by zero. Per-metric valid/missing counts are included in results.csv. "
          "Raw judge responses, sentence-topic matrices, cross-focus matrices and individual failures are in scores/.", "",
          f"Warnings recorded: {len(warnings)}.", ""]
lines += ["GLIDER valid / total counts (TG and J-FG count focus pairs; other columns count summaries):", "",
          "| Split | Method | Budget | TG | FR | FF | RD | J-FG |",
          "|---|---|---|---|---|---|---|---|"]
for row in rows:
    counts = [f"{row[f'{metric}_valid']}/{row[f'{metric}_valid'] + row[f'{metric}_missing']}"
              for metric in ("TG", "FR", "FF", "RD", "J-FG")]
    lines.append(f"| {row['split']} | {row['method']} | {row['budget']} | " + " | ".join(counts) + " |")
lines.append("")
if pending:
    lines.append("Pending tasks: " + ", ".join(pending))
(ROOT / "REPORT.md").write_text("\n".join(lines) + "\n")
print(json.dumps({key: status[key] for key in ("complete", "completed_tasks", "completed_requests", "pending")}))
