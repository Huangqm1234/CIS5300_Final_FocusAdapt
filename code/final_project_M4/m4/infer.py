import argparse
import json
from pathlib import Path

from .core import ROOT, load_generator, read_yaml
from .generate import predict
from .optimization import create_optimizer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "phase1.yaml")
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "results/checkpoints/best.safetensors")
    parser.add_argument("--input", type=Path, required=True, help="JSON with article and request fields")
    args = parser.parse_args()
    cfg = read_yaml(args.config)
    sample = json.loads(args.input.read_text())
    article, request = sample["article"], sample["request"]
    if request["doc_id"] != article["doc_id"] or request["budget_tokens"] != cfg["budget"]:
        parser.error("Article ID or budget mismatch")
    engine = load_generator()
    adapter = create_optimizer(engine, cfg)
    adapter.load(args.checkpoint)
    rows = predict(engine, {article["doc_id"]: article}, [request], cfg, "soft", adapter)
    print(rows[0]["generated_text"])


if __name__ == "__main__":
    main()
