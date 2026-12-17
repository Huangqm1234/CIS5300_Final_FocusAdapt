from collections import Counter
import re

PARSER_VERSION = "canonical-conservative-v1"
TOKEN_MARGIN = 3


def required_topics(request, article):
    topics = [t for t in article["topics"] if t["topic_id"] in request["required_topic_ids"]]
    labels = [t["label"] for t in topics]
    if len(set(labels)) != len(labels) or any(label != label.strip() for label in labels):
        raise ValueError(f"{request['request_id']}: canonical topic labels must be unique without outer whitespace")
    return topics


def generation_cap(budget):
    if type(budget) is not int or budget <= TOKEN_MARGIN:
        raise ValueError(f"budget must exceed the {TOKEN_MARGIN}-token global margin")
    return budget - TOKEN_MARGIN


def sentence_complete(text):
    return bool(re.search(r'''[.!?]["'”’\)\]]*$''', text.strip()))


def parse_sections(text, topics):
    
    expected = {f"### {t['label']}": t["topic_id"] for t in topics}
    ids = [t["topic_id"] for t in topics]
    if len(expected) != len(topics) or len(set(ids)) != len(ids):
        raise ValueError("Parser requires unique canonical headings and topic IDs")
    bare_labels = {t["label"] for t in topics} | {t["label"] + ":" for t in topics}
    boundaries, offset = [], 0
    body_lines = []
    for number, line in enumerate(text.splitlines(keepends=True), 1):
        heading = line.rstrip("\r\n").rstrip(" \t")
        if (re.match(r"^[ \t]*(?:#|```|~~~)", heading)
                or re.fullmatch(r"\s*(?:\*\*[^*]+\*\*|__[^_]+__):?\s*", heading)
                or heading.strip() in bare_labels):
            boundaries.append({"start": offset, "line": number, "heading": heading,
                               "topic_id": expected.get(heading)})
        elif line.strip():
            body_lines.append(line.strip())
        offset += len(line)
    counts = Counter(b["topic_id"] for b in boundaries if b["topic_id"] is not None)
    order = [ids.index(b["topic_id"]) for b in boundaries if b["topic_id"] is not None]
    out_of_order = order != sorted(order)
    duplicates = [topic for topic in ids if counts[topic] > 1]
    sections, spans, unassigned = {}, {}, []

    def unassign(start, end):
        if start < end:
            unassigned.append({"start": start, "end": end, "text": text[start:end]})

    unassign(0, boundaries[0]["start"] if boundaries else len(text))
    for index, boundary in enumerate(boundaries):
        start = boundary["start"]
        end = boundaries[index + 1]["start"] if index + 1 < len(boundaries) else len(text)
        topic = boundary["topic_id"]
        if topic is not None and counts[topic] == 1 and not out_of_order:
            sections[topic] = text[start:end]
            spans[topic] = {"start": start, "end": end}
        else:
            unassign(start, end)
    missing = [topic for topic in ids if not counts[topic]]
    unparseable = [topic for topic in ids if counts[topic] and topic not in sections]
    bodies = {topic: "".join(section.splitlines(keepends=True)[1:]) for topic, section in sections.items()}
    extras = [b for b in boundaries if b["topic_id"] is None]
    diagnostics = {
        "parser_version": PARSER_VERSION, "section_spans": spans,
        "recognized_heading_ids": [b["topic_id"] for b in boundaries if b["topic_id"] is not None],
        "missing_topic_ids": missing, "duplicate_heading_ids": duplicates,
        "duplicate_heading_occurrences": sum(counts[t] - 1 for t in duplicates),
        "out_of_order": out_of_order, "unparseable_topic_ids": unparseable,
        "unscored_topic_ids": [topic for topic in ids if topic not in sections],
        "extra_headings": extras, "unassigned_text": unassigned,
        "empty_body_topic_ids": [topic for topic, body in bodies.items() if not body.strip()],
        "section_sentence_complete": {topic: sentence_complete(body) for topic, body in bodies.items()},
        "repeated_body_line_count": sum(n - 1 for n in Counter(body_lines).values()),
        "structure_ok": not (missing or duplicates or out_of_order or extras
                             or any(span["text"].strip() for span in unassigned)),
    }
    return sections, diagnostics
