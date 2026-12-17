import argparse
from collections import Counter
import json
from pathlib import Path
import re

from scripts.score import split_units


def audit(records):
    requests = []
    totals = Counter()
    for row in records:
        sections = []
        for topic, text in row["topic_sections"].items():
            body = "\n".join(text.splitlines()[1:]).strip()
            events = [e for e in row["generation_metadata"]["constraint_events"] if e["topic_id"] == topic]
            units = split_units(text)
            flags = []
            if len(re.findall(r"\w+", body)) < 3:
                flags.append("fewer_than_three_words")
            if body.count("(") != body.count(")") or body.count("[") != body.count("]"):
                flags.append("unbalanced_delimiters")
            if len(set(units)) != len(units):
                flags.append("repeated_sentence_unit")
            if any(e["reason"] == "deadline_boundary" for e in events):
                flags.append("deadline_closure")
            totals.update(flags)
            totals["sections"] += 1
            totals["flagged_sections"] += bool(flags)
            sections.append(dict(topic_id=topic, is_focus=topic == row["focus_topic_id"],
                                 body=body, heuristic_sentence_units=len(units), flags=flags,
                                 intervention_counts=dict(Counter(e["reason"] for e in events))))
        requests.append(dict(request_id=row["request_id"], doc_id=row["doc_id"], budget=row["budget_tokens"],
                             sections=sections))
    return dict(caveat="Flags identify review targets only. Deadline closure can be grammatical; unflagged prose can be false or incomplete. Sentence units use the unchanged scorer heuristic.",
                counts=dict(totals), requests=requests)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    meta = json.loads(args.predictions.with_suffix(".jsonl.meta.json").read_text())
    if meta["status"] != "complete":
        raise ValueError("Audit complete runs only; do not treat partial samples as a full result")
    result = audit([json.loads(line) for line in args.predictions.read_text().splitlines()])
    with args.output.open("x") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")
    print(json.dumps(result["counts"]))


if __name__ == "__main__":
    main()
