from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import tempfile

PROJECT_ROOT = Path(__file__).resolve().parents[1]

PREDICTION_FIELDS = ("request_id", "pair_id", "doc_id", "focus_topic_id", "required_topic_ids", "budget_tokens")


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def digest(data):
    return hashlib.sha256(data).hexdigest()


def atomic_write(path, text):
    path = Path(path)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                     prefix="." + path.name, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            stream.write(text)
            stream.flush()
            os.fsync(stream.fileno())
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)


def write_metadata(path, metadata):
    atomic_write(path, json.dumps(metadata, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def count_tokens(tokenizer, text):
    return len(tokenizer.encode(text, add_special_tokens=False))
