import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from datetime import datetime, timezone

from scripts.hardware_comparison import compare_runs


def load(path):
    return json.loads(path.read_text())


def save(path, value):
    with path.open("x") as stream:
        json.dump(value, stream, indent=2)
        stream.write("\n")


def rows(directory):
    return [json.loads(line) for line in (directory / "predictions.jsonl").read_text().splitlines()]


def identity(directory):
    return load(directory / "predictions.jsonl.meta.json")["identity"]


def runtime(directory):
    info = load(directory / "runtime.json")
    environment = info.pop("environment")
    info.update({k: environment[k] for k in ("packages", "torch_cuda_version", "hostname", "slurm_job_id")})
    return info


def main():
    plan_path = Path(sys.argv[1]).resolve()
    plan = load(plan_path)
    root = Path(plan["project_root"])
    research = root / "outputs/strong_baseline/iterative_research"
    split = plan.get("split", "dev")
    if split not in ("train", "dev"):
        raise ValueError("Controlled research does not authorize Test")
    for name, expected in plan["sha256"].items():
        with Path(name).open("rb") as stream:
            actual = hashlib.file_digest(stream, "sha256").hexdigest()
        if actual != expected:
            raise ValueError(f"Frozen provenance mismatch: {name}")
    default_control = research / plan["runs"][0]["id"]
    scope = plan.get("scope", "screen")
    for run in plan["runs"]:
        control = research / run.get("control", default_control.name)
        directory = research / run["id"]
        if any((directory / name).exists() for name in ("job_id.txt", "predictions.jsonl", "command_exit_code.txt")):
            raise ValueError("Refusing duplicate execution; use a new run or audited resume")
        (directory / "job_id.txt").write_text(os.environ["SLURM_JOB_ID"] + "\n")
        snapshot = Path(run["snapshot"])
        prefix = [sys.executable, str(root / "scripts/frozen_research.py"), str(snapshot)]
        prediction = directory / "predictions.jsonl"
        commands = [
            ("generation", prefix + ["scripts.iterative_strong", "--split", split, "--experiment", str(directory / "config.json"), "--output", str(prediction)]),
            ("validation", prefix + ["scripts.research_summary", "--predictions", str(prediction), "--output", str(directory / "validation.json")]),
            ("score", prefix + ["scripts.score", "--predictions", str(prediction), "--gold-facts", str(root / "dataset/V1/M1_Data_Submission" / split / "facts.jsonl"), "--output-json", str(directory / "score.json"), "--local-files-only"]),
            ("summary", prefix + ["scripts.research_summary", "--predictions", str(prediction), "--score", str(directory / "score.json"), "--output", str(directory / "summary.json")]),
        ]
        if directory != control and run["role"] != "repeat":
            commands.append(("comparison", prefix + ["scripts.research_compare", "--candidate", str(directory / "score.json"), "--comparator", str(control / "score.json"), "--output", str(directory / "comparison.json")]))
        save(directory / "commands.json", commands)
        event = dict(timestamp=datetime.now(timezone.utc).isoformat(), experiment=run["id"],
                     job_id=os.environ["SLURM_JOB_ID"], role=run["role"], control=control.name,
                     config=load(directory / "config.json"), plan=str(plan_path), scope=scope)
        try:
            for label, command in commands:
                with (directory / f"{label}.log").open("x") as log:
                    subprocess.run(command, cwd=root, stdout=log, stderr=subprocess.STDOUT, check=True,
                                   env={**os.environ, "FOCUSADAPT_RUNTIME_PATH": str(directory / "runtime.json")})
                if label == "validation":
                    current = rows(directory)
                    selected = {r["request_id"] for r in current}
                    reference = [r for r in rows(control) if r["request_id"] in selected]
                    result = compare_runs(reference, current, identity(control), identity(directory),
                                          runtime(control), runtime(directory), changed_keys=run["changed_keys"])
                    save(directory / "control_audit.json", result)
                    if run["role"] == "repeat" and result["exact_matches"] != result["requests"]:
                        raise ValueError("Same-device A/A differs; inspect before candidate attribution")
                    if directory == control and split == "dev" and plan.get("compare_historical", True):
                        old = research / "exp_014"
                        historic = compare_runs([r for r in rows(old) if r["request_id"] in selected], current,
                                                identity(old), identity(control), {"historical_gpu": "A6000; UUID unavailable"},
                                                runtime(control), historical=True, paired_same_device=True)
                        save(directory / "historical_comparison.json", historic)
            event.update(status="completed", summary=load(directory / "summary.json"),
                         runtime=runtime(directory), acceptance=f"{scope}; pending qualitative review and selection")
            (directory / "command_exit_code.txt").write_text("0\n")
        except BaseException as error:
            event.update(status="failed", error=repr(error))
            (directory / "command_exit_code.txt").write_text("1\n")
            raise
        finally:
            save(directory / "terminal_event.json", event)
            with (research / "experiments.jsonl").open("a") as stream:
                stream.write(json.dumps(event) + "\n")
            with (research / "experiments.md").open("a") as stream:
                stream.write(f"\n### {run['id']} — {event['status']} ({event['timestamp']})\n\n"
                             f"Role: {run['role']}; same-allocation control: {control.name}; Slurm {event['job_id']}. "
                             f"Exact commands, frozen plan/hashes, hardware, diagnostics, metrics and failures: "
                             f"`{run['id']}/terminal_event.json`, `commands.json`, `control_audit.json`. "
                             f"Scope: {scope}; not final selection.\n")


if __name__ == "__main__":
    main()
