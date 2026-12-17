import argparse
import csv
import json
import math
from pathlib import Path
from statistics import mean

from .core import ROOT, aligned, digest, score, split
from .feedback import summarize, teacher_weights


def require(condition, label):
    if not condition:
        raise ValueError(label)


def verify(out):
    manifest = json.loads((out / "manifest.json").read_text())
    cfg = manifest["config"]
    _, train, val = split(cfg)
    summary = json.loads((out / "summary.json").read_text())
    history = score.read_jsonl(out / "epochs.jsonl")
    steps = score.read_jsonl(out / "steps.jsonl")
    require(len(history) == cfg["epochs"] + 1, "epoch count")
    require(len(steps) == cfg["epochs"] * math.ceil(len(train) / cfg["batch_size"]), "step count")
    for epoch in range(1, cfg["epochs"]+1):
        seen = [k for s in steps if s["epoch"] == epoch for k in s["requests"]]
        require(sorted(seen) == sorted(manifest["train"]), "training coverage or validation leakage")
    require(all(math.isfinite(s["grad_norm"]) and s["grad_norm"] > 0 for s in steps), "gradients")
    audit = summary["audit"]
    require(audit["base_trainable"] == audit["base_gradients"] == 0 and audit["base_versions_unchanged"],
            "frozen model")
    winner = max(history[1:], key=lambda h: (h["selection_score"], -h["validation_ce"], -h["epoch"]))
    require(summary["validation"]["soft_trained"] == winner, "selection rule")
    ckpts = out / "checkpoints"
    best = (ckpts / "best.safetensors").read_bytes()
    require(digest(best) == audit["checkpoint_sha256"] and audit["reload_ce_checked"], "checkpoint")
    require(best == (ckpts / f"soft_{winner['epoch']}.safetensors").read_bytes(), "selected weights")
    require(best != (ckpts / "soft_0.safetensors").read_bytes(), "unchanged prompt")

    records = []
    for name in ["teacher", "m3", "strong_v2"] + [f"soft_{i}" for i in range(len(history))]:
        requests = train if name == "teacher" else val
        rows = aligned(score.read_jsonl(out / f"{name}.jsonl"), requests)
        result = json.loads((out / f"{name}.scores.json").read_text())
        require(result["glider"] is False and result["version"] == "FocusAdapt-V2", "evaluation")
        scores = aligned(result["requests"], requests)
        for r, s in zip(rows, scores, strict=True):
            g = r["generation_metadata"]
            require(g["enable_thinking"] is False, "summary thinking")
            require(len(g["generated_token_ids"]) == g["generated_tokens"] <= cfg["budget"]-3, "cap")
            require(g["output_tokens"] == s["output_tokens"] <= cfg["budget"], "output size")
            require(r["generated_text"] == s["generated_text"], "scored different summary")
            require(("planning_metadata" in r) == (name in ("m3", "teacher")), "planning")
            require("NLI" not in s["errors"], "NLI failure")
        metrics = summarize(rows, result)
        if name == "teacher":
            require(teacher_weights(result) == json.loads((out / "weights.json").read_text()), "weights")
            expected = summary["teacher_train"]
        elif name.startswith("soft_"):
            expected = history[int(name.split("_")[1])]
        else:
            expected = summary["validation"][name]
        require(all(expected[k] == v for k, v in metrics.items()), f"summary mismatch: {name}")
        if name == "teacher":
            continue
        for pair in result["pairs"]:
            ids = pair["request_ids"]
            members = [r for r in scores if r["request_id"] in ids]
            require(len(members) == 2, "incomplete swap")
            records.append(dict(method=name, article=manifest["titles"][members[0]["doc_id"]],
                                pair_id=pair["pair_id"], EG=pair["metrics"]["EG"],
                                FEC=mean(r["metrics"]["FEC"] for r in members),
                                BEC=mean(r["metrics"]["BEC"] for r in members),
                                passed=sum(r["metrics"]["Comp."] for r in members)))
    with (out / "pairs.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=records[0])
        writer.writeheader()
        writer.writerows(records)
    print(f"Verified {len(steps)} updates and {len(records)} validation pair results.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=ROOT / "results")
    verify(parser.parse_args().out)
