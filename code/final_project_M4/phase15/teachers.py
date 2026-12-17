from collections import defaultdict
from final_project_M3.src import simple_baseline as simple, strong_v1, strong_baseline, token_budget
from final_project_M3.src.common import PREDICTION_FIELDS
from m4.core import load_generator, save_rows, score
from m4.generate import decode, predict
from m4.feedback import Feedback
from .common import CFG, OLD, TEACHERS, checked, inputs


def strong_one(engine, articles, batch):
    messages = [strong_v1.build_messages(r, articles[r["doc_id"]]) for r in batch]
    outputs = decode(engine, messages, strong_baseline.generation_cap(CFG["budget"]))
    rows = []
    for r, (text, info) in zip(batch, outputs, strict=True):
        info["output_tokens"] = token_budget.check_completion(
            engine.tokenizer, text, CFG["budget"], [], r["request_id"])
        rows.append(dict({k: r[k] for k in PREDICTION_FIELDS}, method="strong_v1",
                         generated_text=text, generation_metadata=info))
    return rows


def simple_batch(engine, articles, batch):

    tok = engine.tokenizer
    rows = [dict({k: r[k] for k in PREDICTION_FIELDS}, method="simple", topic_sections={},
                 generation_metadata=dict(mode="strict", topics={}, generated_tokens=0, input_tokens=0))
            for r in batch]
    all_plans = [simple.section_plan(r, articles[r["doc_id"]], tok, "strict") for r in batch]
    for i in range(max(map(len, all_plans))):
        groups = defaultdict(list)
        for j, (r, plans) in enumerate(zip(batch, all_plans, strict=True)):
            if i >= len(plans):
                continue
            plan = plans[i]
            future = [p["heading"] for p in plans[i+1:]]
            prefix = "\n\n".join(rows[j]["topic_sections"].values())
            plan.update(token_budget.body_allowance(tok, r["budget_tokens"], plan["target_tokens"],
                                                     prefix, plan["heading"], future, r["request_id"]))
            messages = simple.build_messages(r, articles[r["doc_id"]], plan, "strict")
            groups[plan["generation_cap"]].append((j, messages, future))
        for cap, items in groups.items():
            outputs = decode(engine, [m for _, m, _ in items], cap)
            for (j, _, future), (text, info) in zip(items, outputs, strict=True):
                plan, row = all_plans[j][i], rows[j]
                meta = row["generation_metadata"]
                row["topic_sections"][plan["topic_id"]] = plan["heading"] + text.strip()
                row["generated_text"] = "\n\n".join(row["topic_sections"].values())
                meta["topics"][plan["topic_id"]] = {**plan, **info}
                for key in ("input_tokens", "generated_tokens"):
                    meta[key] += info[key]
                meta["output_tokens"] = token_budget.check_completion(
                    tok, row["generated_text"], CFG["budget"], future, row["request_id"])
    score.validate_inputs(rows, [])
    return rows


def main():
    articles, train, _ = inputs()
    checked(OLD / "teacher.jsonl", train)
    TEACHERS.mkdir(exist_ok=True)
    engine = load_generator()
    feedback = Feedback(engine.tokenizer, articles)
    for name in ("strong_v2", "strong_v1", "simple"):
        path = TEACHERS / f"{name}.jsonl"
        if name == "strong_v2":
            predict(engine, articles, train, CFG, name, path=path)
        else:
            rows = score.read_jsonl(path) if path.exists() else []
            size = CFG["generation_batch"] if name == "strong_v1" else len(train)
            generate = strong_one if name == "strong_v1" else simple_batch
            for i in range(len(rows), len(train), size):
                print(name, i, flush=True)
                rows.extend(generate(engine, articles, train[i:i+size]))
                save_rows(path, rows)
        rows = checked(path, train)
        target = TEACHERS / f"{name}.scores.json"
        if not target.exists():
            result = feedback.evaluate(rows, target)
            print(name, result["metrics"], flush=True)


if __name__ == "__main__":
    main()
