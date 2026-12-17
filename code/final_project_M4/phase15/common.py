import json
import os
from pathlib import Path

from m4.core import ROOT, aligned, digest, prepare, read_yaml, score, write_metadata

OLD = ROOT / "results"
OUT = Path(os.environ.get("PHASE15_OUT", ROOT / "results_1_5")).resolve()
if OUT.is_relative_to(OLD.resolve()) or OUT in OLD.resolve().parents:
    raise ValueError("Use an independent Phase 1.5 output directory")
TEACHERS = OUT / "teachers"
CFG = read_yaml(ROOT / "phase1.yaml")


def read(path):
    return json.loads(path.read_text())


def snapshot():
    return {str(p.relative_to(OLD)): digest(p.read_bytes()) for p in sorted(OLD.rglob("*")) if p.is_file()}


def inputs():
    articles, train, val = prepare(CFG, OUT)
    if read(OUT / "manifest.json") != read(OLD / "manifest.json"):
        raise ValueError("Phase 1 split, data, code or settings changed")
    audit = OUT / "phase1_sha256.json"
    hashes = snapshot()
    if audit.exists() and read(audit) != hashes:
        raise ValueError("Phase 1 artifacts changed")
    if not audit.exists():
        write_metadata(audit, hashes)
    if (len(train), len(val), CFG["budget"], CFG["batch_size"], CFG["epochs"]) != (16, 8, 300, 2, 5):
        raise ValueError("Expected Phase 1 settings")
    return articles, train, val


def checked(path, requests):
    return aligned(score.read_jsonl(path), requests)
