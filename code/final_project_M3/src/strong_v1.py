from . import strong_baseline

METHOD = 'pure-strong-v1'
SYSTEM_PROMPT = """You are an assistant producing a source-grounded explanation.
Cover every required topic and prioritize information relevant to the user's specified focus.
Use only the supplied source. Do not invent facts.
Output only the explanation, using the exact required topic headings in source order."""
USER_TEMPLATE = """Article: {title}

Full source excerpts:
{source}

Required topics (in source order):
{required_topic_labels}

User's focus topic: {focus_topic_label}

Total maximum output length: {budget_tokens} Qwen tokens, including headings and separators.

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
