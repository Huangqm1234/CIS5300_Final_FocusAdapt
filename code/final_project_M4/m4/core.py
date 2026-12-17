import json
import random
from pathlib import Path

import yaml
from final_project_M3.src import data, generation, score
from final_project_M3.src.common import PROJECT_ROOT as M3, atomic_write, digest, write_metadata

ROOT = Path(__file__).resolve().parents[1]


def read_yaml(path):
    return yaml.safe_load(path.read_text())


def save_rows(path, rows):
    atomic_write(path, "".join(json.dumps(r, ensure_ascii=False, allow_nan=False) + "\n" for r in rows))


def split(cfg):
    articles, original = data.load_inputs(M3 / "data", "train")
    n, m = cfg["train_articles"], cfg["validation_articles"]
    if min(n, m) < 1:
        raise ValueError("Both partitions need articles")
    docs = random.Random(cfg["split_seed"]).sample(sorted(articles), n + m)
    if "doc_ids" in cfg:
        docs = cfg["doc_ids"]
        if len(docs) != n + m or len(set(docs)) != len(docs) or not set(docs) <= articles.keys():
            raise ValueError("Expected distinct training-set documents")
    requests = [r for r in data.derive_requests(original) if r["budget_tokens"] == cfg["budget"]]

    def paired(ids):
        rows = []
        for doc in ids:
            pair = [r for r in requests if r["doc_id"] == doc]
            if (len(pair) != 2 or pair[0]["pair_id"] != pair[1]["pair_id"]
                    or pair[0]["focus_topic_id"] == pair[1]["focus_topic_id"]):
                raise ValueError(f"Incomplete focus swap: {doc}")
            rows.extend(pair)
        return rows

    return {d: articles[d] for d in docs}, paired(docs[:n]), paired(docs[n:])


def prepare(cfg, out):
    articles, train, val = split(cfg)
    out.mkdir(parents=True, exist_ok=True)
    files = [*sorted((M3 / "data/train").glob("*.jsonl")), *sorted((M3 / "prompts").glob("*.txt")),
             *sorted((M3 / "configs").glob("*.yaml")), *sorted((M3 / "src").glob("*.py"))]
    manifest = dict(config=cfg, source="final_project_M3/data/train",
                    train=[r["request_id"] for r in train], validation=[r["request_id"] for r in val],
                    titles={d: a["title"] for d, a in articles.items()},
                    sha256={str(p.relative_to(M3)): digest(p.read_bytes()) for p in files})
    path = out / "manifest.json"
    if path.exists() and json.loads(path.read_text()) != manifest:
        raise ValueError("Inputs or settings changed. Choose a new output directory.")
    write_metadata(path, manifest)
    return articles, train, val


def load_generator():
    from transformers import AutoTokenizer
    cfg = read_yaml(M3 / "configs/model_qwen3_4b.yaml")
    cfg["local_dir"] = str(ROOT / cfg["local_dir"])
    folder, decoding = generation.check_model_config(cfg)
    tokenizer = AutoTokenizer.from_pretrained(folder, local_files_only=True, padding_side="left")
    engine = generation.Generator(folder, tokenizer, decoding, require_bf16=True)
    engine.model.requires_grad_(False)
    return engine


def aligned(rows, requests):
    for row, request in zip(rows, requests, strict=True):
        if any(row[k] != request[k] for k in ("request_id", "pair_id", "focus_topic_id",
                                             "doc_id", "budget_tokens", "required_topic_ids")):
            raise ValueError("Prediction order or metadata does not match manifest")
    return rows
