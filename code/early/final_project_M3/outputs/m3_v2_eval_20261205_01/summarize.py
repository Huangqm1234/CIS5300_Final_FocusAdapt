import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
manifest = json.loads((ROOT / "manifest.json").read_text())
metrics = ("FEC", "BEC", "TG", "EG", "BU", "Comp.", "FR", "FF", "RD", "J-FG")
rows, unfinished = [], []
for task in manifest["tasks"]:
    name = f"plan_{task['split']}_b{task['budget']}"
    path = ROOT / "scores" / f"{name}.scores.json"
    if not path.exists():
        status = ROOT / "status" / f"{name}.json"
        unfinished.append(json.loads(status.read_text()) if status.exists() else {"task": name, "state": "pending"})
        continue
    result = json.loads(path.read_text())
    run = result["run"]
    assert result["version"] == "FocusAdapt-V2"
    assert len(result["requests"]) == task["expected_requests"]
    assert {r["request_id"] for r in result["requests"]} == {r["request_id"] for r in task["requests"]}
    assert len(result["pairs"]) == task["expected_requests"] // 2
    assert run["nli"]["dtype"] == "torch.float32"
    assert run["nli"]["batch_size"] == 16 and run["nli"]["max_length"] == 512
    assert run["threshold"] == 0.5
    assert run["glider"]["dtype"] == "torch.float16" and run["glider"]["topic_batch_size"] == 1
    assert run["glider"]["do_sample"] is False and run["glider"]["num_beams"] == 1
    assert run["glider"]["max_length"] == 8192 and run["glider"]["max_new_tokens"] == 1024
    for filename, digest in run["implementation_sha256"].items():
        assert digest == manifest["scoring_code_sha256"][f"src/{filename}"]
    row = dict(split=task["split"], budget=task["budget"], requests=len(result["requests"]), pairs=len(result["pairs"]))
    row.update(result["metrics"])
    for metric in metrics:
        if metric == "Comp.":
            valid = sum(r["metrics"][metric] is not None for r in result["requests"])
            counts = {"valid": valid, "missing": len(result["requests"]) - valid}
        else:
            counts = result["eligibility"][metric]
        row[f"{metric}_valid"] = counts["valid"]
        row[f"{metric}_missing"] = counts["missing"]
    rows.append(row)

summary = dict(complete=len(rows) == len(manifest["tasks"]), completed_tasks=len(rows),
               total_tasks=len(manifest["tasks"]), rows=rows, unfinished=unfinished)
(ROOT / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
if rows:
    with (ROOT / "results.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        for row in rows:
            writer.writerow({key: "null" if value is None else json.dumps(value) if isinstance(value, dict) else value
                             for key, value in row.items()})
lines = ["# M3 — frozen FocusAdapt-V2 evaluation", "",
         f"Completed {len(rows)}/8 tasks. Missing scores remain null; unfinished tasks are listed in summary.json.", "",
         "NLI FP32, batch 16, length 512, threshold ≥0.5; GLIDER serial FP16, greedy, beams 1, length 8192, output 1024.", "",
         "FEC/BEC/BU: percent; TG/EG: percentage points. Each value is followed by valid/missing counts.", "",
         "| Split | Budget | " + " | ".join(metrics) + " |", "|---|---|" + "---|" * len(metrics)]
for row in rows:
    values = []
    for metric in metrics:
        value = row[metric]
        rendered = "null" if value is None else f"{value['passed']}/{value['total']}" if isinstance(value, dict) else f"{value:.2f}"
        values.append(f"{rendered} ({row[f'{metric}_valid']}/{row[f'{metric}_missing']})")
    lines.append(f"| {row['split']} | {row['budget']} | " + " | ".join(values) + " |")
(ROOT / "REPORT.md").write_text("\n".join(lines) + "\n")
print(json.dumps({"completed_tasks": len(rows), "total_tasks": len(manifest["tasks"])}))
