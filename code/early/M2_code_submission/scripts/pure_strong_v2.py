from time import perf_counter
from scripts import simple_baseline as simple
from scripts.strong_baseline import required_topics, parse_sections, generation_cap, TOKEN_MARGIN
from scripts.token_budget import count_tokens, check_completion
from scripts.score import validate_inputs

METHOD = 'pure-strong-v2'
SYSTEM_PROMPT = """You are an assistant producing a source-grounded explanation.

Cover all required topics and preserve essential information from each topic.

Prioritize important and relevant information about the user's specified focus topic.

Use only the supplied source. Do not invent facts.

Use each required topic heading exactly once, in the specified source order.

Output only the final explanation."""
USER_TEMPLATE = """Article: {title}

Full source excerpts:
{source}

Required topics (in source order):
{required_topic_labels}

User request:
Explain {title} using only the supplied source.
Cover all required topics.
Pay special attention to {focus_topic_label} while preserving essential information about every other required topic.

Total maximum output length: {budget_tokens} Qwen tokens, including all headings and separators.

Write the complete explanation now."""


def build_messages(request, article):
    topics = required_topics(request, article)
    return [{'role': 'system', 'content': SYSTEM_PROMPT}, {'role': 'user', 'content': USER_TEMPLATE.format(
        title=article['title'],
        source='\n\n'.join(f"### {t['label']}\n{t['text']}" for t in article['topics']),
        required_topic_labels='\n'.join(f"### {t['label']}" for t in topics),
        focus_topic_label=next(t['label'] for t in topics if t['topic_id'] == request['focus_topic_id']),
        budget_tokens=request['budget_tokens'])}]


def validate_record(record, request, article, tokenizer, fingerprint):
    if any(record[k] != request[k] for k in simple.PREDICTION_FIELDS):
        raise ValueError('Request metadata mismatch')
    audit = record['generation_metadata']
    ids = audit['generated_token_ids']
    text = record['generated_text']
    cap = generation_cap(request['budget_tokens'])
    prompt = tokenizer.apply_chat_template(build_messages(request, article), tokenize=False,
                                           add_generation_prompt=True, enable_thinking=False)
    expected = dict(run_fingerprint=fingerprint, method=METHOD, generation_calls=1,
                    generation_cap=cap, token_margin=TOKEN_MARGIN,
                    prompt_sha256=simple.digest(prompt.encode()), input_tokens=count_tokens(tokenizer, prompt),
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


def generate_request(request, article, tokenizer, generator, fingerprint):
    start = perf_counter()
    cap = generation_cap(request['budget_tokens'])


    _, audit = generator.generate_body(build_messages(request, article), cap)
    text = audit['decoded_body_before_strip']
    eos = generator.model.generation_config.eos_token_id
    audit['eos_token_ids'] = eos if isinstance(eos, list) else [eos]
    audit['finish_reason'] = 'generation_cap' if audit['finish_reason'] == 'safety_cap' else audit['finish_reason']
    record = {k: request[k] for k in simple.PREDICTION_FIELDS}
    sections, diagnostics = parse_sections(text, required_topics(request, article))
    record.update(generated_text=text, topic_sections=sections, parser_diagnostics=diagnostics,
                  generation_metadata={**audit, 'run_fingerprint': fingerprint, 'method': METHOD,
                      'generation_calls': 1, 'generation_cap': cap, 'token_margin': TOKEN_MARGIN,
                      'actual_output_tokens': count_tokens(tokenizer, text), 'request_seconds': perf_counter()-start})
    validate_record(record, request, article, tokenizer, fingerprint)
    return record
