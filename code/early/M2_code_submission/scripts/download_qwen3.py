import argparse
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

import yaml
from huggingface_hub import HfApi, snapshot_download

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def main():
    config = yaml.safe_load((PROJECT_ROOT / "configs/model_qwen3_4b.yaml").read_text())
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-id", default=config["model_id"])
    parser.add_argument("--local-dir", type=Path, default=PROJECT_ROOT / config["local_dir"])
    parser.add_argument("--revision", help="Hub revision; defaults to the configured pinned SHA.")
    args = parser.parse_args()

    local_dir = args.local_dir.expanduser().resolve()
    local_dir.mkdir(parents=True, exist_ok=True)
    metadata_path = local_dir / "model_metadata.json"
    previous = None
    if metadata_path.exists():
        previous = json.loads(metadata_path.read_text())
        if previous["repo_id"] != args.model_id:
            raise ValueError("This directory contains a different model; choose a new --local-dir.")
    elif any(local_dir.iterdir()):
        raise ValueError("Existing files have no model metadata. Inspect them or use an empty directory.")

    revision = args.revision
    if revision is None:
        revision = previous["revision"] if previous else config["revision"]
        if not previous and args.model_id != config["model_id"]:
            revision = "main"
    info = HfApi().model_info(args.model_id, revision=revision, files_metadata=True, token=False)
    if previous and previous["revision"] != info.sha:
        raise ValueError("This directory is pinned to another revision; choose a new --local-dir.")

    metadata = {
        "repo_id": args.model_id,
        "revision": info.sha,
        "local_path": str(local_dir),
        "download_status": "pending",
        "total_size_bytes": sum(file.size for file in info.siblings),
        "files": {file.rfilename: file.size for file in info.siblings},
    }

    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n")
    download_args = dict(repo_id=args.model_id, revision=info.sha, local_dir=local_dir, token=False)
    plan = snapshot_download(**download_args, dry_run=True)
    required_bytes = sum(file.file_size for file in plan if file.will_download)
    free_bytes = shutil.disk_usage(local_dir).free
    print(f"Model: {args.model_id}\nRevision: {info.sha}\nDirectory: {local_dir}", flush=True)
    print(f"Download: {required_bytes / 2**30:.2f} GiB; free disk: {free_bytes / 2**30:.2f} GiB", flush=True)
    if free_bytes < required_bytes + 512 * 2**20:
        raise RuntimeError(f"Insufficient disk: need {required_bytes + 512 * 2**20} free bytes.")

    metadata["download_status"] = "downloading"
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n")


    snapshot_download(**download_args)
    for name, expected_size in metadata["files"].items():
        if (local_dir / name).stat().st_size != expected_size:
            raise RuntimeError(f"Downloaded file has an unexpected size: {name}")

    metadata["download_status"] = "complete"
    metadata["completed_at_utc"] = datetime.now(timezone.utc).isoformat()
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n")
    print(f"Download complete. Metadata: {metadata_path}")


if __name__ == "__main__":
    main()
