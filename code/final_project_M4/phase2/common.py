from pathlib import Path
import json
import os
from m4.core import ROOT, aligned, digest, prepare, read_yaml, save_rows, score, write_metadata

P1 = ROOT / "results"
P15 = ROOT / "results_1_5"
OUT = Path(os.environ.get("PHASE2_OUT", ROOT / "results_2")).resolve()
if not OUT.is_relative_to(ROOT) or OUT == ROOT or any(
        OUT.is_relative_to(ROOT / n) for n in ("results", "results_1_5", "phase15", "m4", "phase2", "models")):
    raise ValueError("Use a separate M4 output directory")
CFG = read_yaml(ROOT / "phase2.yaml")
ARMS = ("H1", "H2", "H3")


def read(path):
    return json.loads(path.read_text())


def dataset():
    data = prepare(read_yaml(ROOT / "phase1.yaml"), OUT)
    if read(OUT / "manifest.json") != read(P15 / "manifest.json"):
        raise ValueError("Phase 1.5 dataset mismatch")
    if [len(x) for x in data] != [12, 16, 8] or any(
            r["budget_tokens"] != 300 for r in data[1]+data[2]):
        raise ValueError("Expected original 8+4 split, B=300")
    return data


def cache_id(text):
    return digest(text.encode())[:20]


def train_dir(text):
    return OUT / "train" / cache_id(text)


def audit_inputs():

    paths = [ROOT/"phase2.yaml", ROOT/"phase1.yaml", ROOT/"phase15/selection.py",
             *sorted((ROOT/"m4").glob("*.py")), *sorted((ROOT/"models").glob("*/model_metadata.json"))]
    paths += [ROOT/"phase2"/name for name in ("decoder.py", "prompts.py", "search.py", "evaluation.py")]
    meta = {str(p.relative_to(ROOT)): digest(p.read_bytes()) for p in paths}
    path = OUT / "run_hashes.json"
    if path.exists() and read(path) != meta:
        raise ValueError("Search implementation changed. Choose a fresh directory.")
    if not path.exists():
        write_metadata(path, meta)
