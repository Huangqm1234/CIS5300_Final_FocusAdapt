import argparse
import json
from pathlib import Path

import yaml

from src import score
from src.common import PROJECT_ROOT, digest
from src.glider import GliderJudge


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("predictions", type=Path, nargs="+")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    config = yaml.safe_load((PROJECT_ROOT / "configs/scoring.yaml").read_text())["glider"]
    articles = {a["doc_id"]: a for a in score.read_jsonl(PROJECT_ROOT / "data/train/articles.jsonl")}
    judge = GliderJudge(config["model_id"], config["revision"], "cuda",
                        PROJECT_ROOT / config["cache_dir"], config["max_length"],
                        config["max_new_tokens"], True, dtype="bfloat16")
    result = {"diagnostic_only": "Cross-focus scores only; not a complete ten-metric evaluation",
              "judge": judge.metadata, "runs": []}
    signature = None
    for path in args.predictions:
        rows = sorted(score.read_jsonl(path), key=lambda row: row["focus_topic_id"])
        current = [(r["request_id"], r["doc_id"], r["focus_topic_id"], r["budget_tokens"]) for r in rows]
        if len(rows) != 2 or (signature is not None and current != signature):
            raise ValueError("Use exactly the same two paired requests for every method")
        signature = current
        article = articles[rows[0]["doc_id"]]
        for row in rows:
            row["judge"] = {"focus_relevance": {}}
        matrix = [[score.focus_rating(judge, row, article, other["focus_topic_id"])
                   for other in rows] for row in rows]
        gain = score.swap_gain(matrix[0][0], matrix[1][0], matrix[1][1], matrix[0][1])
        result["runs"].append({"predictions": str(path), "input_sha256": digest(path.read_bytes()),
                               "matrix": matrix, "J-FG": gain,
                               "ratings": [r["judge"]["focus_relevance"] for r in rows]})
        args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
        print(path, "matrix", matrix, "J-FG", gain, flush=True)


if __name__ == "__main__":
    main()
