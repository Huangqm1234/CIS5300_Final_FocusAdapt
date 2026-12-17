import gc
import sys

import torch

from src import m3_cli, score
from scripts.score_m3_batched import BatchedJudge, batched_evaluate


def main():
    output, method, doc_id, budget = sys.argv[1:]
    m3_cli.main(["--split", "train", "--budget", budget, "--max-pairs", "1",
                 "--doc-id", doc_id, "--methods", method, "--output-dir", output])

    gc.collect()
    torch.cuda.empty_cache()
    sys.argv = ["score", "--predictions", f"{output}/{method}.jsonl",
                "--gold-facts", "data/train/facts.jsonl", "--articles", "data/train/articles.jsonl",
                "--tokenizer-path", "models/Qwen3-4B", "--device", "cuda", "--judge-dtype", "float16",
                "--local-files-only", "--output-json", f"{output}/{method}.scores.json"]
    score.GliderJudge = BatchedJudge
    score.evaluate = batched_evaluate
    score.main()


if __name__ == "__main__":
    main()
