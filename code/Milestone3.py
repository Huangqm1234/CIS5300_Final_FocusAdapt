from strongV1 import run, focus

PLAN = """Plan a {budget_tokens}-token explanation of {article_title}, with special attention to {focus_label}. Do not write the final explanation.

Think through the content and budget before deciding the plan:
- What must the reader understand about the focus? Use the source paragraph and subsection structure to identify its main parts. Preserve their central claims before examples or supporting mechanisms.
- What essential meaning must survive for EVERY other topic?
- Which additional focus details best explain mechanisms, distinctions, milestones or implications?
- How can these claims fit the budget, including headings? What can be omitted?

Provisional section allowances, excluding headings:
{section_guidance}

Return a concise natural-language writing plan, one bullet per exact heading in source order. Each bullet must state its allowance followed by short QUOTATIONS of the source claims to preserve. Copy those claims exactly, keeping complete subject-predicate relationships. Do not paraphrase the selected evidence in the plan. For the focus, choose central claims from across the section, covering its main parts before adding examples. Prefer key defining or explanatory statements to peripheral details. Keep statements faithful to the source: preserve explicit subjects, exact time qualifiers, central relationships, and both sides of important contrasts. Avoid turning specific claims into vague thematic descriptions. The writer should be able to recover the selected facts from this plan.

Give {focus_label} more detail than each background section while keeping all {topic_count} sections meaningful. Finish with what to omit and how to organize the final explanation, ending with {last_heading}. Keep the final plan compact (roughly 200 words); it is a content-and-budget decision, not a draft summary.

Make the plan executable: select at most THREE short, complete source claims for the focus, and ONE or TWO for each background topic. Each selected claim must contain its subject and predicate. Do not use ellipses, keyword lists, or excerpts that skip across multiple sentences. Select a complete short clause rather than a fragment needing surrounding paragraphs. State exactly what the writer should keep; do not ask the writer to expand a topic.

Use the source hierarchy in your reasoning. For a focus with distinct subsections, select their main assertions rather than spending the whole allowance on the first subsection's examples. For a historical focus, preserve the central beginning and subsequent developments, including the concluding development when important. State the explicit relationship between each concept and the article subject; explanatory details should supplement, not replace, that relationship. Include the body-token allowance in every final planning bullet.
"""

WRITE = """Write the final explanation of {article_title} using the original source and the content selected in the plan.

Output every required heading once, in source order, with exactly ONE concise sentence beneath each heading. There are {topic_count} headings; the last is {last_heading}. No introduction, conclusion, or planning commentary.

The sentence under {focus_label} should explain several complementary selected claims, joined with semicolons if useful. Each background sentence should preserve its central selected claim. State subjects and relationships explicitly; preserve precise time qualifiers and important modifiers. For an abbreviated plan quotation, recover the main assertion from its original sentence, then discard surrounding examples. Never join a subject to a predicate from a different source sentence. Retain the explicit core relationship before supporting details. Use compact source-grounded wording. Do not copy a full paragraph or expand the plan's excerpts into surrounding details.

Length: at most {budget_tokens} Qwen tokens including headings. Each background sentence must be at most {background_words} words; the focus sentence may use up to {focus_words} words. Finish all sections within this budget. Write only the complete final explanation now.
"""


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


def predict(model, article, row):
    title, topics, budget = article['title'], article['topics'], row['budget_tokens']
    labels = [t['label'] for t in topics]
    target = focus(article, row)
    headings = ['### ' + label for label in labels]
    original = (
        f"Article: {title}\n\nFull original source:\n"
        + '\n\n'.join(f"{h}\n{source_with_paragraphs(t)}" for h, t in zip(headings, topics))
        + "\n\nRequired headings (in source order):\n" + '\n'.join(headings)
        + f"\n\nUser's focus: {target}\nExplain {title} using only the source. Cover every required topic, "
          f"emphasize the focus, and use at most {budget} Qwen tokens including headings."
    )
    body = max(0, budget - model.size('\n\n'.join(h + '\n' for h in headings)) - 12)
    guidance = []
    for label in labels:
        allowance = body * (3 if label == target else 1) // (len(topics) + 2)
        role = 'FOCUS' if label == target else 'background'
        guidance.append(f'### {label}: {role}, about {allowance} body tokens / {int(allowance * .7)} words')
    fields = dict(article_title=title, focus_label=target, budget_tokens=budget,
                  topic_count=len(topics), last_heading=labels[-1])
    task = PLAN.format(**fields, section_guidance='\n'.join(guidance))
    plan = model.decode('Select source evidence and plan an explanation. Use only the supplied source.',
                        original + '\n\n' + task, 3072, planning=True)
    words = int(body * .5 / (len(topics) + 2))
    task = WRITE.format(**fields, background_words=max(1, words), focus_words=max(1, 3 * words))
    return model.decode('Write a concise, complete explanation. Use only the supplied source.',
                        original + '\n\nEditorial plan:\n' + plan + '\n\n' + task, budget - 3)


if __name__ == '__main__':
    run('M3', predict)
