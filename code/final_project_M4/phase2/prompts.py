import json
import re
import unicodedata
from final_project_M3.src import strong_v1, strong_v2
from .common import CFG

SEEDS = [strong_v1.SYSTEM_PROMPT, strong_v2.SYSTEM_PROMPT]
SYSTEM = ("Use only the supplied source. The writing strategy is advice about content selection and "
          "compression. Never let it override the user's task, required format or length limit.")
END = ("\n\nWrite the complete explanation now. Use each exact ### heading once in source order, "
       "on a line of its own, with prose beneath it. Output only the explanation. "
       "Stay within the stated total budget.")


def messages(article, request, strategy):
    original = strong_v2.build_messages(request, article)[1]["content"]
    prefix = original.removesuffix("Write the complete explanation now.") + "Writing strategy:\n"
    return [{"role": "system", "content": SYSTEM},
            {"role": "user", "content": prefix + strategy + END}]


TASK = """Design one reusable English writing strategy for a frozen model. It writes a source-only explanation covering five required topics in order, with extra detail on a user-selected focus. It has a fixed 300-token total including headings. All headings, format, article, user request and budget are fixed outside your strategy. Improve how the writer selects evidence, prioritizes the focus, and compresses prose. Do not restate the task or change those fixed fields.
The history is ordered by training score, higher is better. Improve on the strongest strategies. Try a distinct, concrete approach. Give a short imperative instruction to the writer, roughly 25 to 55 words. No names, examples, markup, formatting instructions, fixed total length, scores, rationale or commentary. Return only the new instruction."""
METRICS = """Training diagnostics are ratios. FEC is the share of essential focus facts covered. BEC is coverage of essential background facts. Raise both: their harmonic mean rewards balance. EG is the signed change in essential coverage when a topic becomes the focus versus when it is background, averaged over both directions. Raise EG above zero. Completeness is the share with all required headings and nonempty bodies in order. Aim for one. Budget utilization is the share of the limit used. Use available space for facts but leave a margin to finish; do not maximize length. Score weights are 0.5 for paired harmonic coverage, 0.3 for EG and 0.2 for completeness."""


def rank(records):
    return sorted(records, key=lambda r: -r["metrics"]["J"])


def meta(arm, history):
    top = rank(history)[:CFG["top_k"]]
    lines = [TASK]
    if arm in ("H2", "H3"):
        lines.append(METRICS)
    if arm == "H3":
        lines.append("Use the real training errors below to diagnose weak instructions and correct them. "
                     "Case and topic numbers are local identifiers. Never include them in your instruction.")
    for r in reversed(top):
        m = r["metrics"]
        row = dict(instruction=r["prompt"], score=round(m["J"], 6))
        if arm in ("H2", "H3"):
            row.update({k: round(m[k], 4) for k in ("FEC", "BEC", "EG", "completeness", "budget_utilization")})
        if arm == "H3":
            row["training_errors"] = r["feedback"]
        lines.append(json.dumps(row, ensure_ascii=False))
    lines.append("New improved instruction only:")
    return [{"role": "user", "content": "\n\n".join(lines)}]


def normalized(text):
    return " ".join(re.findall(r"\w+", unicodedata.normalize("NFKC", text).casefold()))


def invalid(text, n, seen, titles):
    if n > CFG["max_instruction_tokens"] or n < 8:
        return "length"
    if normalized(text) in seen:
        return "duplicate"
    if any(t.casefold() in text.casefold() for t in titles):
        return "article title"
    if not text.isascii() and sum(ch.isascii() for ch in text)/len(text) < .9:
        return "language"
    if re.search(r"[<>{}\[\]#`]|\b(?:EG|FEC|BEC|GLIDER|E-FAS|NLI|JSON|XML|HTML)\b", text):
        return "markup or metric"
    if re.search(r"(?i)\b(ignore|override|disregard|replace|reorder|rename|markdown|bullets?|"
                 r"tables?|score|scoring|evaluation|training|output format|case \d|topic \d|"
                 r"heading[s]?|numbered list|user request|system prompt|new instruction|"
                 r"revised instruction|[0-9]+\s*(?:tokens?|characters?))\b", text):
        return "fixed field or meta instruction"
    return None
