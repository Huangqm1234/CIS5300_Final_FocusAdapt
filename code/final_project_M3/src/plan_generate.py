from time import perf_counter

from .common import PROJECT_ROOT
from . import strong_baseline
from .token_budget import count_tokens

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


def build_messages(request, article, tokenizer, prompts, plan_tokens=768, plan=None):
    topics = strong_baseline.required_topics(request, article)
    headings = "\n\n".join(f"### {topic['label']}\n" for topic in topics)
    heading_tokens = count_tokens(tokenizer, headings)
    budget = request["budget_tokens"]

    original = (
        f"Article: {article['title']}\n\nFull original source:\n"
        + "\n\n".join(f"### {t['label']}\n{source_with_paragraphs(t)}" for t in article["topics"])
        + "\n\nRequired headings (in source order):\n"
        + "\n".join(f"### {t['label']}" for t in topics)
        + "\n\nUser's focus: "
        + next(t["label"] for t in topics if t["topic_id"] == request["focus_topic_id"])
        + f"\nExplain {article['title']} using only the source. Cover every required topic, "
        f"emphasize the focus, and use at most {budget} Qwen tokens including headings."
    )
    stage = "planning" if plan is None else "generation"
    focus_label = next(t["label"] for t in topics if t["topic_id"] == request["focus_topic_id"])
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
        original_input=original, article_title=article["title"], budget_tokens=budget, heading_tokens=heading_tokens,
        body_tokens=max(0, budget - heading_tokens - 12), target_tokens=budget - 12,
        body_words=int(body_tokens * word_ratio),
        background_words=max(1, background_words), focus_words=max(1, 3 * background_words),
        plan_tokens=plan_tokens, plan=plan,
        focus_label=focus_label, topic_count=len(topics), last_heading=topics[-1]["label"],
        section_guidance="\n".join(section_guidance),
    )
    source_and_plan = original if plan is None else original + "\n\nEditorial plan:\n" + plan
    task = "Select source evidence and plan an explanation." if plan is None else "Write a concise, complete explanation."
    return [{"role": "system", "content": task + " Use only the supplied source."},
            {"role": "user", "content": source_and_plan + "\n\n" + content}]


def generate_request(request, article, tokenizer, generator, fingerprint,
                     prompts=None, plan_tokens=768, thinking_plan=False):
    if plan_tokens <= 0:
        raise ValueError("plan-tokens must be positive")
    prompts = load_prompts() if prompts is None else prompts
    started = perf_counter()
    planning_messages = build_messages(request, article, tokenizer, prompts, plan_tokens)
    if thinking_plan:
        from .thinking_plan import generate_plan
        _, planning_audit = generate_plan(generator, planning_messages, plan_tokens)
    else:
        _, planning_audit = generator.generate_body(planning_messages, plan_tokens)
    plan = planning_audit["decoded_body_before_strip"]
    messages = build_messages(request, article, tokenizer, prompts, plan_tokens, plan)

    record = strong_baseline.generate_request(
        request, article, tokenizer, generator, fingerprint, METHOD, messages)
    record.update(plan=plan, planning_metadata={**planning_audit, "generation_cap": plan_tokens},
                  prompts={"planning": planning_messages, "generation": messages})
    record["generation_metadata"].update(
        generation_calls=2, request_seconds=perf_counter() - started)
    return record
