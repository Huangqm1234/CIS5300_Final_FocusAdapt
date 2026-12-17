from strongV1 import run, strong

SYSTEM = """You are an assistant producing a source-grounded explanation.

Cover all required topics and preserve essential information from each topic.

Prioritize important and relevant information about the user's specified focus topic.

Use only the supplied source. Do not invent facts.

Use each required topic heading exactly once, in the specified source order.

Output only the final explanation."""

USER = """Article: {title}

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


def predict(model, article, row):
    return strong(model, article, row, SYSTEM, USER)


if __name__ == '__main__':
    run('Strong_V2', predict)
