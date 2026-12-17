from time import perf_counter

from .common import PROJECT_ROOT, PREDICTION_FIELDS, count_tokens
from .generation import generate_plan
from .sections import required_topics, parse_sections

METHOD = "plan-and-generate-v1"
PROMPT_DIR = PROJECT_ROOT / "prompts"


def load_prompts(directory=PROMPT_DIR):
    return {stage: (directory / f"{stage}.txt").read_text(encoding="utf-8")
            for stage in ("planning", "generation")}


def source_with_paragraphs(topic):
    
    parts, cursor = [], 0
    for paragraph in topic.get("paragraphs", []):
        start = paragraph["start_char"]
        parts.append(topic["text"][cursor:start])
        heading = " > ".join(paragraph.get("heading_path", []))
        parts.append("\n\n" + (f"Source subsection: {heading}\n" if heading else ""))
        cursor = start
    parts.append(topic["text"][cursor:])
    return "".join(parts)


def build_messages(request, article, tokenizer, prompts, plan=None):
    topics = required_topics(request, article)
    headings = "\n\n".join(f"### {topic['label']}\n" for topic in topics)
    heading_tokens = count_tokens(tokenizer, headings)
    budget = request["budget_tokens"]
    focus_label = next(t["label"] for t in topics if t["topic_id"] == request["focus_topic_id"])

    original = (
        f"Article: {article['title']}\n\nFull original source:\n"
        + "\n\n".join(f"### {t['label']}\n{source_with_paragraphs(t)}" for t in article["topics"])
        + "\n\nRequired headings (in source order):\n"
        + "\n".join(f"### {t['label']}" for t in topics)
        + "\n\nUser's focus: "
        + focus_label
        + f"\nExplain {article['title']} using only the source. Cover every required topic, "
        f"emphasize the focus, and use at most {budget} Qwen tokens including headings."
    )
    stage = "planning" if plan is None else "generation"
    body_tokens = max(0, budget - heading_tokens - 12)
    word_ratio = 0.7 if plan is None else 0.5
    background_words = int(body_tokens * word_ratio / (len(topics) + 2))

    section_guidance = []
    for topic in topics:
        focused = topic["topic_id"] == request["focus_topic_id"]
        allowance = body_tokens * (3 if focused else 1) // (len(topics) + 2)
        section_guidance.append(
            f"### {topic['label']}: {'FOCUS' if focused else 'background'}, "
            f"about {allowance} body tokens / {int(allowance * word_ratio)} words")
    content = prompts[stage].format(
        article_title=article["title"], budget_tokens=budget,
        background_words=max(1, background_words), focus_words=max(1, 3 * background_words),
        focus_label=focus_label, topic_count=len(topics), last_heading=topics[-1]["label"],
        section_guidance="\n".join(section_guidance),
    )
    source_and_plan = original if plan is None else original + "\n\nEditorial plan:\n" + plan
    task = "Select source evidence and plan an explanation." if plan is None else "Write a concise, complete explanation."
    return [{"role": "system", "content": task + " Use only the supplied source."},
            {"role": "user", "content": source_and_plan + "\n\n" + content}]


def generate_request(request, article, tokenizer, generator, fingerprint,
                     prompts=None, plan_tokens=3072):
    
    cap = request["budget_tokens"] - 3
    if plan_tokens <= 0 or cap <= 0:
        raise ValueError("plan-tokens must be positive and summary budget must exceed 3")
    prompts = load_prompts() if prompts is None else prompts
    started = perf_counter()
    planning_messages = build_messages(request, article, tokenizer, prompts)
    _, planning_audit = generate_plan(generator, planning_messages, plan_tokens)
    plan = planning_audit["decoded_body_before_strip"]
    messages = build_messages(request, article, tokenizer, prompts, plan=plan)
    _, audit = generator.generate_body(messages, cap)

    text = audit["decoded_body_before_strip"]
    output_tokens = count_tokens(tokenizer, text)
    if output_tokens > request["budget_tokens"]:
        raise ValueError(f"{request['request_id']}: output exceeds its token budget")
    eos = generator.model.generation_config.eos_token_id
    audit.update(eos_token_ids=eos if isinstance(eos, list) else [eos],
                 finish_reason="generation_cap" if audit["finish_reason"] == "safety_cap" else audit["finish_reason"],
                 run_fingerprint=fingerprint, method=METHOD, generation_calls=2,
                 generation_cap=cap, token_margin=3, actual_output_tokens=output_tokens,
                 request_seconds=perf_counter() - started)
    sections, diagnostics = parse_sections(text, required_topics(request, article))
    return {
        **{key: request[key] for key in PREDICTION_FIELDS},
        "generated_text": text, "topic_sections": sections, "parser_diagnostics": diagnostics,
        "plan": plan, "planning_metadata": {**planning_audit, "generation_cap": plan_tokens},
        "generation_metadata": audit,
        "prompts": {"planning": planning_messages, "generation": messages},
    }
