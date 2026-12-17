import argparse
import json
from pathlib import Path

import yaml

from .core import ROOT, aligned, prepare, save_rows, score, split


def subset(source, out, n, m, epochs):
    base = json.loads((source / "manifest.json").read_text())
    cfg = base["config"]
    _, train, val = split(cfg)
    if not (0 < n <= len(train)//2 and 0 < m <= len(val)//2 and epochs > 0):
        raise ValueError("Subset must fit in the source partitions")
    docs = [r["doc_id"] for r in train[:2*n:2] + val[:2*m:2]]
    cfg = dict(cfg, train_articles=n, validation_articles=m, doc_ids=docs, epochs=epochs)
    out.mkdir(parents=True, exist_ok=False)
    _, short_train, short_val = prepare(cfg, out)
    if json.loads((out / "manifest.json").read_text())["sha256"] != base["sha256"]:
        raise ValueError("Source data or M3 code changed")
    for name, requests in [("teacher", short_train), ("m3", short_val), ("strong_v2", short_val)]:
        rows = score.read_jsonl(source / f"{name}.jsonl")[:len(requests)]
        save_rows(out / f"{name}.jsonl", aligned(rows, requests))
    (out / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    print(f"Copied {n} training pairs and {m} validation pairs. No model loaded.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=ROOT / "results")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--train-pairs", type=int, default=2)
    parser.add_argument("--val-pairs", type=int, default=1)
    parser.add_argument("--epochs", type=int, default=1)
    args = parser.parse_args()
    subset(args.source, args.out, args.train_pairs, args.val_pairs, args.epochs)
