import argparse
import json
from pathlib import Path

import yaml

from src.common import PROJECT_ROOT
from src import score
from scripts.score_m3_batched import CollectJudge


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("predictions", type=Path)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    config = yaml.safe_load((PROJECT_ROOT / "configs/scoring.yaml").read_text())
    model = yaml.safe_load((PROJECT_ROOT / "configs/model_qwen3_4b.yaml").read_text())
    tokenizer, _ = score.load_output_tokenizer(PROJECT_ROOT / model["local_dir"], model)
    classifier = score.NLIClassifier(config["model_id"], config["revision"], args.device,
                                     config["batch_size"], config["max_length"],
                                     PROJECT_ROOT / config["cache_dir"], True)
    result = score.evaluate(
        score.read_jsonl(args.predictions), score.read_jsonl(PROJECT_ROOT / "data/train/facts.jsonl"),
        score.read_jsonl(PROJECT_ROOT / "data/train/articles.jsonl"), tokenizer,
        classifier, CollectJudge(), config["threshold"])
    result["diagnostic_only"] = "NLI and structure only; GLIDER was not run"
    result["nli"] = classifier.metadata
    output = args.predictions.with_suffix(".screen.json")
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(result["metrics"], indent=2))
    print(f"Diagnostic only: {output}")


if __name__ == "__main__":
    main()
