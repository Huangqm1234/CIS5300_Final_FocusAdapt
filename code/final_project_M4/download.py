import hashlib
import json
import os
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent
CURL = ["curl", "--fail", "--silent", "--show-error", "--location", "--retry", "4"]


def fetch(job):
    folder, url, info = job
    path = folder / info["rfilename"]
    tmp = path.with_suffix(path.suffix + f".{os.getpid()}.partial")
    if not path.exists():
        subprocess.run(CURL + [url, "-o", tmp], check=True)
    source = path if path.exists() else tmp
    if source.stat().st_size != info["size"]:
        raise ValueError(f"Size mismatch: {path}")
    if "lfs" in info:
        digest, expected = hashlib.sha256(), info["lfs"]["sha256"]
    else:
        digest, expected = hashlib.sha1(f"blob {info['size']}\0".encode()), info["blobId"]
    with source.open("rb") as stream:
        while chunk := stream.read(4 << 20):
            digest.update(chunk)
    if digest.hexdigest() != expected:
        raise ValueError(f"Checksum mismatch: {path}")
    if source == tmp:
        tmp.replace(path)
    print("Verified", path.name, flush=True)


def download(name):
    cfg = yaml.safe_load((ROOT.parent / "final_project_M3/configs" / f"{name}.yaml").read_text())
    model, rev = cfg["model_id"], cfg["revision"]
    folder = ROOT / "models" / model.split("/")[-1]
    folder.mkdir(parents=True, exist_ok=True)
    api = f"https://huggingface.co/api/models/{model}/revision/{rev}?blobs=true"
    meta = json.loads(subprocess.check_output(CURL + [api]))
    if meta["sha"] != rev:
        raise ValueError("Revision mismatch")
    files = [f for f in meta["siblings"] if "/" not in f["rfilename"] and
             f["rfilename"].endswith((".json", ".txt", ".safetensors", ".model"))]
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(fetch, [(folder, f"https://huggingface.co/{model}/resolve/{rev}/{f['rfilename']}", f)
                              for f in files]))
    (folder / "model_metadata.json").write_text(json.dumps(dict(
        repo_id=model, revision=rev, download_status="complete", files=files), indent=2))


if __name__ == "__main__":
    download("model_qwen3_4b")
    download("scoring")
