from . import strong_baseline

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
    return strong_baseline.build_messages(request, article, SYSTEM_PROMPT, USER_TEMPLATE)


def validate_record(record, request, article, tokenizer, fingerprint):
    strong_baseline.validate_record(
        record, request, article, tokenizer, fingerprint, METHOD, build_messages(request, article)
    )


def generate_request(request, article, tokenizer, generator, fingerprint):
    return strong_baseline.generate_request(
        request, article, tokenizer, generator, fingerprint, METHOD, build_messages(request, article)
    )
