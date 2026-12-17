import torch
from final_project_M3.src import strong_v1, strong_baseline
from final_project_M3.src.common import PREDICTION_FIELDS
from final_project_M3.src.token_budget import check_completion
from m4.generate import decode
from .common import OUT, P1, P15, aligned, read, save_rows, score, write_metadata
from .evaluation import assess, measure
from .prompts import messages

CACHED = {
    "Strong V2": (P1 / "strong_v2.jsonl", P1 / "strong_v2.scores.json"),
    "M3": (P1 / "m3.jsonl", P1 / "m3.scores.json"),
    "E0": (P1 / "soft_0.jsonl", P1 / "soft_0.scores.json"),
    "E1": (P1 / "soft_5.jsonl", P1 / "soft_5.scores.json"),
    **{name: (P15/name/"predictions.jsonl", P15/name/"scores.json") for name in ("E3", "E4")}
}


def reference(paths, requests):
    rows = aligned(score.read_jsonl(paths[0]), requests)
    m, pairs = measure(rows, read(paths[1]))
    return dict(metrics=m, pairs=pairs)


def held_out_batch(engine, articles, val, strategy=None):
    
    texts = [strong_v1.build_messages(r, articles[r["doc_id"]]) if strategy is None
             else messages(articles[r["doc_id"]], r, strategy) for r in val]
    output = decode(engine, texts, strong_baseline.generation_cap(300))
    rows = []
    for (text, info), r in zip(output, val, strict=True):
        info["output_tokens"] = check_completion(engine.tokenizer, text, 300, [], r["request_id"])
        rows.append(dict({k: r[k] for k in PREDICTION_FIELDS},
                         method="strong_v1" if strategy is None else "hard",
                         generated_text=text, generation_metadata=info))
    return rows


def validate(engine, decoder, feedback, articles, val, winners):
    if winners != read(OUT/"locked.json")["winners"]:
        raise ValueError("No frozen training selection")


    seed = max(read(OUT/"seeds.json"), key=lambda r: r["metrics"]["J"])
    winners = {"H0": seed, **winners}
    root = OUT/"validation"
    root.mkdir(exist_ok=True)
    unique = {}
    for arm, record in winners.items():
        unique.setdefault(record["id"], record["prompt"])
    missing = {k:t for k,t in unique.items() if not (root/k/"predictions.jsonl").exists()}
    for key, strategy in missing.items():
        rows = held_out_batch(engine, articles, val, strategy)
        (root/key).mkdir(exist_ok=True)
        save_rows(root/key/"predictions.jsonl", rows)
    folder = root/"strong_v1"
    folder.mkdir(exist_ok=True)
    if not (folder/"predictions.jsonl").exists():
        save_rows(folder/"predictions.jsonl", held_out_batch(engine, articles, val))
    comparison = {"Strong V1": assess(folder, val, feedback, False)}
    for name, paths in CACHED.items():
        comparison[name] = reference(paths, val)
    for arm, rec in winners.items():
        comparison[arm] = assess(root/rec["id"], val, feedback, False)
        comparison[arm]["train_J"] = rec["metrics"]["J"]
        comparison[arm]["id"] = rec["id"]
    for name in ("strong_v1", "strong_v2"):
        src = P15/"teachers"
        rows = score.read_jsonl(src/f"{name}.jsonl")
        m, _ = measure(rows, read(src/f"{name}.scores.json"))
        comparison["Strong V"+name[-1]]["train_J"] = m["J"]
    train_m3, _ = measure(score.read_jsonl(P1/"teacher.jsonl"), read(P1/"teacher.scores.json"))
    comparison["M3"]["train_J"] = train_m3["J"]
    if any(p.grad is not None or p.requires_grad for p in engine.model.parameters()):
        raise ValueError("Model changed")
    write_metadata(OUT/"summary.json", dict(comparison=comparison, gpu=torch.cuda.get_device_name(),
                   torch=torch.__version__, peak_allocated=torch.cuda.max_memory_allocated(),
                   requires_grad=0, parameters=sum(p.numel() for p in engine.model.parameters())))
    print("Final J", {k: round(v["metrics"]["J"], 5) for k,v in comparison.items()}, flush=True)
