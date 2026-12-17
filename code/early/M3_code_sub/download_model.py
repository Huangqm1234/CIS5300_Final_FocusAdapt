import argparse
import json
from pathlib import Path

import yaml
from huggingface_hub import snapshot_download

from src.common import PROJECT_ROOT, write_metadata
from src.generation import MODEL_REGISTRY


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-config", type=Path, default=PROJECT_ROOT / "configs/model_qwen3_4b.yaml")
    args = parser.parse_args()
    config = yaml.safe_load(args.model_config.read_text())
    if MODEL_REGISTRY.get(config["model_id"]) != config["revision"]:
        raise ValueError("Use the pinned Qwen3-4B checkpoint")
    local = (PROJECT_ROOT / config["local_dir"]).resolve()
    local.mkdir(parents=True, exist_ok=True)
    metadata_path = local / "model_metadata.json"
    identity = {"repo_id": config["model_id"], "revision": config["revision"]}
    if metadata_path.exists():
        previous = json.loads(metadata_path.read_text())
        if any(previous.get(key) != value for key, value in identity.items()):
            raise ValueError("This directory contains another checkpoint; choose a new local_dir")
    elif any(local.iterdir()):
        raise ValueError("Existing model files have no provenance; choose an empty local_dir")
    write_metadata(metadata_path, {**identity, "download_status": "downloading"})
    snapshot_download(repo_id=config["model_id"], revision=config["revision"], local_dir=local, token=False)
    write_metadata(metadata_path, {**identity, "download_status": "complete"})
    print(f"Model saved to {local}")


if __name__ == "__main__":
    main()
