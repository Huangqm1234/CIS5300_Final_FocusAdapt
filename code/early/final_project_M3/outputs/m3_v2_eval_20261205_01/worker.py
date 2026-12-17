import json
import os
from pathlib import Path
import subprocess
import sys
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parent
MANIFEST = json.loads((ROOT / "manifest.json").read_text())
task = MANIFEST["tasks"][int(os.environ["SLURM_ARRAY_TASK_ID"])]
name = f"plan_{task['split']}_b{task['budget']}"
output = ROOT / "predictions" / name
prediction = output / "plan.jsonl"
status = {"task": name, "job_id": os.environ.get("SLURM_JOB_ID"), "state": "running"}


def save_status():
    status["updated_at_utc"] = datetime.now(timezone.utc).isoformat()
    (ROOT / "status" / f"{name}.json").write_text(json.dumps(status, indent=2) + "\n")


generation = [sys.executable, "plan-and-generate.py", "--split", task["split"],
              "--budget", str(task["budget"]), "--max-pairs", str(task["expected_requests"] // 2),
              "--methods", "plan", "--thinking-plan", "--plan-tokens", "3072",
              "--output-dir", str(output)]
scoring = [sys.executable, str(ROOT / "score_logged_fp16.py"), "--predictions", str(prediction),
           "--gold-facts", f"data/{task['split']}/facts.jsonl", "--articles", f"data/{task['split']}/articles.jsonl",
           "--tokenizer-path", "models/Qwen3-4B", "--device", "cuda", "--judge-dtype", "float16",
           "--threshold", "0.5", "--batch-size", "16", "--max-length", "512",
           "--judge-max-length", "8192", "--judge-max-new-tokens", "1024", "--local-files-only",
           "--output-json", str(ROOT / "scores" / f"{name}.scores.json")]
status.update(generation_command=generation, scoring_command=scoring)
save_status()
print(json.dumps(status), flush=True)
try:
    status["stage"] = "generate"
    save_status()
    subprocess.run(generation, cwd=ROOT / "code", check=True)
    records = [json.loads(line) for line in prediction.read_text().splitlines()]
    actual = [{key: row[key] for key in expected} for row, expected in zip(records, task["requests"], strict=True)]
    assert actual == task["requests"], "Generated requests differ from the three baseline request lists"
    assert json.loads(prediction.with_suffix(".jsonl.meta.json").read_text())["status"] == "complete"
    status.update(stage="score", generated_requests=len(records))
    save_status()
    environment = dict(os.environ, M3_JUDGE_LOG=str(ROOT / "scores" / f"{name}.judge.jsonl"))
    subprocess.run(scoring, cwd=ROOT / "code", env=environment, check=True)
    status.update(state="complete", stage="complete")
except Exception as error:
    status.update(state="failed", error=str(error))
    raise
finally:
    save_status()
