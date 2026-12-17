import argparse
import json
from pathlib import Path
from m4.core import load_generator
from m4.generate import decode
from final_project_M3.src.strong_baseline import generation_cap
from .common import ARMS, OUT, CFG
from .prompts import messages


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", choices=("H0", *ARMS), required=True)
    parser.add_argument("--input", type=Path, required=True, help="JSON containing article and request")
    args = parser.parse_args()
    record = json.loads(args.input.read_text())
    article, request = record["article"], record["request"]
    if (request["doc_id"] != article["doc_id"] or request["budget_tokens"] != 300 or
            request["focus_topic_id"] not in request["required_topic_ids"]):
        parser.error("Mismatched FocusAdapt request")
    strategy = (OUT / args.arm / "best.txt").read_text().strip()
    engine = load_generator()
    if len(engine.tokenizer.encode(strategy, add_special_tokens=False)) > CFG["max_instruction_tokens"]:
        raise ValueError("Instruction too long")
    text, _ = decode(engine, [messages(article, request, strategy)], generation_cap(300))[0]
    print(text)


if __name__ == "__main__":
    main()
