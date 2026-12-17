import json
from pathlib import Path

import yaml
from huggingface_hub import snapshot_download


def main():
    root = Path(__file__).resolve().parents[1]
    config = yaml.safe_load((root / "configs/model_qwen3_4b.yaml").read_text())
    dest = root / config["local_dir"]
    meta_path = dest / "model_metadata.json"
    if meta_path.exists():
        metadata = json.loads(meta_path.read_text())
        if metadata["repo_id"] != config["model_id"] or metadata["revision"] != config["revision"]:
            raise ValueError("Existing assets have different provenance")
    snapshot_download(repo_id=config["model_id"], revision=config["revision"], local_dir=dest,
                      allow_patterns=["tokenizer.json", "tokenizer_config.json", "config.json"], token=False)
    if not meta_path.exists():
        meta_path.write_text(json.dumps(dict(repo_id=config["model_id"], revision=config["revision"],
                                           download_status="tokenizer_only"), indent=2) + "\n")


if __name__ == "__main__":
    main()
