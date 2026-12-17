import csv
import math
from statistics import mean
from types import SimpleNamespace

from tokenizers import Tokenizer
from final_project_M3.src import simple_baseline
from m4.core import ROOT, digest, score
from .common import CFG, OLD, OUT, TEACHERS, checked, inputs, read
from .selection import aggregate, pair_scores, targets


def require(ok, message):
    if not ok:
        raise ValueError(message)


def close(a, b):
    return math.isclose(a, b, abs_tol=1e-5, rel_tol=1e-5)


def table(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def check_generation(rows, tok):
    for r in rows:
        meta = r["generation_metadata"]
        parts = list(meta["topics"].values()) if r["method"] == "simple" else [meta]
        for info in parts:
            ids = info["generated_token_ids"]
            require(len(ids) == info["generated_tokens"] <= info["generation_cap"], "Length")
            require(info["enable_thinking"] is False, "Unexpected thinking")
        require(sum(p["generated_tokens"] for p in parts) == meta["generated_tokens"], "Counting")
        text = r["generated_text"]
        require(len(tok.encode(text, add_special_tokens=False).ids) == meta["output_tokens"] <= 300, "Budget")
        if r["method"] != "simple":
            require(tok.decode(meta["generated_token_ids"]) == text, "Output text")


def replay_simple(rows, articles, train, tok):

    encoder = SimpleNamespace(encode=lambda text, **kw: tok.encode(text, **kw).ids)
    for row, r in zip(rows, train, strict=True):
        topics = iter(row["generation_metadata"]["topics"].values())

        def generate_body(messages, cap):
            info = next(topics)
            require(cap == info["generation_cap"], "Simple slot cap")
            return tok.decode(info["generated_token_ids"]).strip(), dict(info)

        original = simple_baseline.generate_request(
            r, articles[r["doc_id"]], encoder, SimpleNamespace(generate_body=generate_body), "replay", "strict")
        require(original["generated_text"] == row["generated_text"], "Simple assembly")


def verify_train(name, student, selection, reference):
    folder = OUT / name
    steps = score.read_jsonl(folder / "steps.jsonl")
    weights = selection["weights"][name]
    require(len(weights) == 8 and min(weights.values()) > 0 and close(mean(weights.values()), 1), "Weights")
    require(len(steps) == len(reference) == 40, "Step count")
    for r, old in zip(steps, reference, strict=True):
        require(r["requests"] == old["requests"] and r["epoch"] == old["epoch"], "Order/leakage")
        pid = next(k for k in weights if all(rid.startswith(k + "_") for rid in r["requests"]))
        require(close(weights[pid], r["pair_weight"]), "Wrong weight")
        require(close(mean(r["ce"]) * weights[pid], r["weighted_ce"]), "Wrong loss")
        require(0 < r["grad_norm"] < math.inf, "Gradient")
    audit = student["audit"]
    require(audit["base_trainable"] == audit["base_gradients"] == 0 and audit["base_versions_unchanged"],
            "Frozen model")
    require(audit["prompt_parameters"] == 81920, "Prompt size")
    history = score.read_jsonl(folder / "epochs.jsonl")
    require([r["epoch"] for r in history] == list(range(6)), "Epoch count")
    for k in ("train_ce", "validation_ce"):
        require(close(student[k], history[-1][k]), "Final loss")
    return history


def main():
    articles, train, val = inputs()
    selection, rows = targets(articles, train)
    require(selection == read(OUT / "selection.json"), "Selection changed")
    require(rows == checked(OUT / "selected.jsonl", train), "Targets changed")
    tok = Tokenizer.from_file(str(ROOT / "models/Qwen3-4B/tokenizer.json"))
    choices = []
    for pair, winner in selection["winners"].items():
        values = {k: scores[pair]["J"] for k, scores in selection["candidates"].items()}
        require(values[winner] == max(values.values()), "Winner")
        choices.append(dict(article=selection["titles"][pair], pair_id=pair, **values, winner=winner,
                            **{k+"_weight": w[pair] for k, w in selection["weights"].items()}))
    table(OUT / "choices.csv", choices)
    for name in selection["candidates"]:
        path = OLD / "teacher.jsonl" if name == "m3" else TEACHERS / f"{name}.jsonl"
        candidates = checked(path, train)
        check_generation(candidates, tok)
        if name == "simple":
            replay_simple(candidates, articles, train, tok)

    students = read(OUT / "summary.json")["students"]
    reference = score.read_jsonl(OLD / "steps.jsonl")
    reference_inputs = checked(OLD / "soft_0.jsonl", val)
    losses, details, comparisons = [], [], []
    for name in ("E0", "E1", "E2", "E3", "E4"):
        student = students[name]
        epoch = 0 if name == "E0" else CFG["epochs"]
        require(student["epoch"] == epoch, "Unequal epoch")
        if name in ("E0", "E1"):
            preds, scores = OLD / f"soft_{epoch}.jsonl", OLD / f"soft_{epoch}.scores.json"
            ckpt = OLD / f"checkpoints/soft_{epoch}.safetensors"
            history = score.read_jsonl(OLD / "epochs.jsonl")[:epoch+1]
        else:
            preds, scores = OUT / name / "predictions.jsonl", OUT / name / "scores.json"
            ckpt = OUT / name / f"epoch_{epoch}.safetensors"
            history = verify_train(name, student, selection, reference)
        require(digest(ckpt.read_bytes()) == student["checkpoint_sha256"], "Checkpoint")
        predictions = checked(preds, val)
        check_generation(predictions, tok)
        for pred, original in zip(predictions, reference_inputs, strict=True):
            require("planning_metadata" not in pred, "Student planned")
            for field in ("input_tokens", "prompt_sha256", "generation_cap", "enable_thinking"):
                require(pred["generation_metadata"][field] == original["generation_metadata"][field],
                        f"{name} changed {field}")
        pairs = pair_scores(predictions, read(scores))
        require(student["pairs"] == pairs, "Pair results")
        metrics = aggregate(pairs, predictions)
        require(all(student["metrics"][k] == v for k, v in metrics.items()), "Evaluation")
        require(close(history[0]["validation_ce"], students["E0"]["validation_ce"]), "Initialization")
        losses.extend(dict(experiment=name, **{k: h[k] for k in
                           ("epoch", "mean_step_loss", "train_ce", "validation_ce")}) for h in history)
        details.extend(dict(experiment=name, pair_id=k, **v) for k, v in pairs.items())
        comparisons.append(dict(experiment=name, train_ce=student["train_ce"],
                                validation_ce=student["validation_ce"], **student["metrics"]))
    table(OUT / "losses.csv", losses)
    table(OUT / "validation_pairs.csv", details)
    table(OUT / "comparison.csv", comparisons)
    print("Verified 64 teacher candidates, 8 intact selections, 120 new updates and 40 validation outputs.")


if __name__ == "__main__":
    main()
