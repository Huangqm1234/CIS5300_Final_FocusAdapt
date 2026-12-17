import argparse
import json
from pathlib import Path

from src.common import PROJECT_ROOT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=PROJECT_ROOT / "data/train")
    args = parser.parse_args()
    for name in ("articles", "requests", "facts"):
        rows = json.loads((args.directory / f"{name}.json").read_text())
        text = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
        output = args.directory / f"{name}.jsonl"
        if output.exists() and output.read_text() != text:
            parser.error(f"Refusing to overwrite different data: {output}")
        output.write_text(text, encoding="utf-8")
        print(f"{output}: {len(rows)} records")


if __name__ == "__main__":
    main()
