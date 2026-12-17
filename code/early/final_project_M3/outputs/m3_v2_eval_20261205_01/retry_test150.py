import json
import os
from pathlib import Path
import subprocess
import sys
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parent
path = ROOT / "status/plan_test_b150.json"
status = json.loads(path.read_text())
prediction = ROOT / "predictions/plan_test_b150/plan.jsonl"
task = json.loads((ROOT / "manifest.json").read_text())["tasks"][4]
rows = [json.loads(line) for line in prediction.read_text().splitlines()]
assert json.loads(prediction.with_suffix(".jsonl.meta.json").read_text())["status"] == "complete"
assert [{key: row[key] for key in expected} for row, expected in zip(rows, task["requests"], strict=True)] == task["requests"]
assert not (ROOT / "scores/plan_test_b150.scores.json").exists()
status.update(state="running", stage="score", job_id=os.environ.get("SLURM_JOB_ID"), generated_requests=len(rows))
status.pop("error", None)


def save():
    status["updated_at_utc"] = datetime.now(timezone.utc).isoformat()
    path.write_text(json.dumps(status, indent=2) + "\n")


save()
try:
    environment = dict(os.environ, M3_JUDGE_LOG=str(ROOT / "scores/plan_test_b150.retry.judge.jsonl"))
    subprocess.run(status["scoring_command"], cwd=ROOT / "code", env=environment, check=True)
    status.update(state="complete", stage="complete")
except Exception as error:
    status.update(state="failed", error=str(error))
    raise
finally:
    save()
    subprocess.run([sys.executable, str(ROOT / "summarize.py")], check=True)
