from collections import Counter
import re
from time import perf_counter

from .common import PREDICTION_FIELDS, digest
from .score import validate_inputs
from .token_budget import count_tokens, check_completion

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


def build_messages(request, article, system_prompt, user_template):
    topics = required_topics(request, article)
    return [{'role': 'system', 'content': system_prompt}, {'role': 'user', 'content': user_template.format(
        title=article['title'],
        source='\n\n'.join(f"### {t['label']}\n{t['text']}" for t in article['topics']),
        required_topic_labels='\n'.join(f"### {t['label']}" for t in topics),
        focus_topic_label=next(t['label'] for t in topics if t['topic_id'] == request['focus_topic_id']),
        budget_tokens=request['budget_tokens'])}]


def validate_record(record, request, article, tokenizer, fingerprint, method, messages):
    if any(record[k] != request[k] for k in PREDICTION_FIELDS):
        raise ValueError('Request metadata mismatch')
    audit = record['generation_metadata']
    ids = audit['generated_token_ids']
    text = record['generated_text']
    cap = generation_cap(request['budget_tokens'])
    prompt = tokenizer.apply_chat_template(messages, tokenize=False,
                                           add_generation_prompt=True, enable_thinking=False)
    expected = dict(run_fingerprint=fingerprint, method=method, generation_calls=1,
                    generation_cap=cap, token_margin=TOKEN_MARGIN,
                    prompt_sha256=digest(prompt.encode()), input_tokens=count_tokens(tokenizer, prompt),
                    generated_tokens=len(ids), cap_hit=len(ids) >= cap,
                    actual_output_tokens=check_completion(tokenizer, text, request['budget_tokens'], [], request['request_id']))
    if any(audit.get(k) != v for k, v in expected.items()):
        raise ValueError('Generation fingerprint/count mismatch')
    eos = getattr(tokenizer, 'eos_token_id', None)

    eos_ids = audit['eos_token_ids']
    if eos not in eos_ids:
        raise ValueError('Missing tokenizer EOS identity')
    finish = 'eos' if ids and ids[-1] in eos_ids else 'generation_cap'
    if (len(ids) > cap or audit['finish_reason'] != finish or
            (finish == 'generation_cap' and len(ids) != cap) or
            text != tokenizer.decode(ids, skip_special_tokens=True) or
            audit['decoded_body_before_strip'] != text or
            audit['raw_generated_text'] != tokenizer.decode(ids, skip_special_tokens=False)):
        raise ValueError('Raw output/EOS/cap mismatch; never repair')
    if '<think>' in audit['raw_generated_text'] or '</think>' in audit['raw_generated_text']:
        raise ValueError('Unexpected thinking output')
    sections, diagnostics = parse_sections(text, required_topics(request, article))
    if record['topic_sections'] != sections or record['parser_diagnostics'] != diagnostics:
        raise ValueError('Parser mismatch')
    validate_inputs([record], [])


def generate_request(request, article, tokenizer, generator, fingerprint, method, messages):
    start = perf_counter()
    cap = generation_cap(request['budget_tokens'])


    _, audit = generator.generate_body(messages, cap)
    text = audit['decoded_body_before_strip']
    eos = generator.model.generation_config.eos_token_id
    audit['eos_token_ids'] = eos if isinstance(eos, list) else [eos]
    audit['finish_reason'] = 'generation_cap' if audit['finish_reason'] == 'safety_cap' else audit['finish_reason']
    record = {k: request[k] for k in PREDICTION_FIELDS}
    sections, diagnostics = parse_sections(text, required_topics(request, article))
    record.update(generated_text=text, topic_sections=sections, parser_diagnostics=diagnostics,
                  generation_metadata={**audit, 'run_fingerprint': fingerprint, 'method': method,
                      'generation_calls': 1, 'generation_cap': cap, 'token_margin': TOKEN_MARGIN,
                      'actual_output_tokens': count_tokens(tokenizer, text), 'request_seconds': perf_counter()-start})
    validate_record(record, request, article, tokenizer, fingerprint, method, messages)
    return record
