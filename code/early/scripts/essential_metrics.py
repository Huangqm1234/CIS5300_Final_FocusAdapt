import argparse
import hashlib
import json
from pathlib import Path

from scripts.score import PROJECT_ROOT, ESSENTIAL_GAIN, add_essential_metrics


def historical_scores():
    
    for size in ("1.7B", "4B"):
        for method, arm in (("S", "simple_strict"), ("D", "strong_direct"), ("C", "strong_constrained")):
            for split in ("dev", "test"):
                if size == "4B":
                    path = f"outputs/model_scale/qwen3_4b/{arm}/{split}/score.json"
                elif method == "S":
                    path = f"outputs/simple_baseline/qwen3_1_7b_strict/{split}_score.json"
                elif method == "D":
                    path = f"outputs/strong_baseline/qwen3_1_7b_direct_strict/{split}_score.json"
                else:
                    path = "outputs/strong_baseline/iterative_research/exp_022/score.json" if split == "dev" else None
                yield size, method, split, path


def augment_saved_score(source, destination, *, model_size, method, split):
    
    source, destination = Path(source), Path(destination)
    data = source.read_bytes()
    result = add_essential_metrics(json.loads(data))
    result["essential_metrics_extension"] = {
        "input_path": str(source.resolve().relative_to(PROJECT_ROOT))
        if source.resolve().is_relative_to(PROJECT_ROOT) else str(source.resolve()),
        "input_sha256": hashlib.sha256(data).hexdigest(),
        "model_size": model_size, "method": method, "split": split,
        "analysis": "post-hoc analysis of frozen Test labels" if split == "test"
        else "post-hoc analysis of frozen Dev labels",
        "decision_source": "original verified fact_decisions and is_essential annotations",
        "new_inference_calls": 0,
    }
    payload = json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("x", encoding="utf-8") as output:
        output.write(payload)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path,
                        default=PROJECT_ROOT / "outputs/evaluation/essential_metrics_extension")
    args = parser.parse_args()
    inventory = list(historical_scores())
    destinations = {
        (size, method, split): args.output_dir / f"qwen3_{size.lower().replace('.', '_')}_{method}_{split}.json"
        for size, method, split, path in inventory if path and (PROJECT_ROOT / path).exists()
    }
    manifest_path = args.output_dir / "manifest.json"
    try:
        for path in [*destinations.values(), manifest_path]:
            if path.exists():
                raise FileExistsError(f"Refusing to overwrite existing output: {path}")
        processed, unavailable = [], []
        for size, method, split, path in inventory:
            identity = {"model_size": size, "method": method, "split": split}
            if (size, method, split) not in destinations:
                unavailable.append({**identity, "input_path": path, "reason": "no saved full-split score available"})
                continue
            destination = destinations[size, method, split]
            result = augment_saved_score(PROJECT_ROOT / path, destination,
                                         model_size=size, method=method, split=split)
            metrics = result["metrics"]
            entry = {**result["essential_metrics_extension"], "output_file": destination.name,
                     "metrics": {key: metrics[key] for key in (
                         "focus_essential_coverage", ESSENTIAL_GAIN, "essential_fas", "essential_fas_defined")},
                     "eligible_requests": metrics["eligible_requests"]["focus_essential_coverage"],
                     "eligible_pairs": metrics["essential_eligible_pair_count"],
                     "pairs_skipped": metrics["essential_pairs_skipped"]}
            processed.append(entry)
            print(f"{size} {method} {split}: {json.dumps(entry['metrics'])}")
        args.output_dir.mkdir(parents=True, exist_ok=True)
        with manifest_path.open("x", encoding="utf-8") as output:
            json.dump({"processed": processed, "unavailable": unavailable}, output, indent=2, allow_nan=False)
            output.write("\n")
        print(f"Processed {len(processed)} scores; unavailable: {json.dumps(unavailable)}")
    except (ValueError, OSError) as error:
        parser.exit(2, f"Essential metrics error: {error}\n")


if __name__ == "__main__":
    main()
