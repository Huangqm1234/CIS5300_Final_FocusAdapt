import random
from dataclasses import replace
from statistics import mean
from time import perf_counter

import torch
import transformers
from torch.nn.utils.rnn import pad_sequence
from safetensors.torch import load_file

from m4.core import digest, load_generator, save_rows, score, write_metadata
from m4.feedback import Feedback
from m4.generate import predict
from m4.soft import SoftPrompt
from m4.train import evaluate_ce
from .common import CFG, OLD, OUT, checked, inputs, read
from .selection import aggregate, pair_scores, targets


class PairPrompt(SoftPrompt):
    

    def losses(self, batch):
        ce, _ = super().losses(batch)
        return ce, ce.mean() * self.pair_weights.get(tuple(batch.ids), 1.0)


def batches_with_targets(strategy, batches, rows):


    labels = {r["request_id"]: strategy.ids(r["generated_text"]) for r in rows}
    if any(y.numel() == 0 for y in labels.values()):
        raise ValueError("Empty target")
    return [replace(b, labels=pad_sequence([labels[k] for k in b.ids], batch_first=True,
                                           padding_value=-100)) for b in batches]


def student_result(rows, scores):
    pairs = pair_scores(rows, scores)
    metrics = aggregate(pairs, rows)
    metrics["cap_hits"] = sum(r["generation_metadata"]["finish_reason"] == "cap" for r in rows)
    return dict(metrics=metrics, pairs=pairs)


def cached_students(val):
    history = score.read_jsonl(OLD / "epochs.jsonl")
    students = {}
    for name, epoch in [("E0", 0), ("E1", CFG["epochs"])]:
        rows = checked(OLD / f"soft_{epoch}.jsonl", val)
        result = student_result(rows, read(OLD / f"soft_{epoch}.scores.json"))
        students[name] = dict(**result, epoch=epoch, target="m3", cached=True,
                              train_ce=history[epoch]["train_ce"], validation_ce=history[epoch]["validation_ce"],
                              checkpoint_sha256=digest((OLD / f"checkpoints/soft_{epoch}.safetensors").read_bytes()))
    return students


def new_strategy(engine):
    obj = PairPrompt(engine, CFG)
    obj.pair_weights = {}
    original = load_file(str(OLD / "checkpoints/soft_0.safetensors"))["prompt"]
    if not torch.equal(obj.prompt.detach().cpu(), original):
        raise ValueError("Phase 1 initialization changed")
    return obj


def train_one(name, engine, feedback, articles, train, val, train_data, val_data, weights):
    folder = OUT / name
    folder.mkdir(exist_ok=True)
    start = perf_counter()
    obj = new_strategy(engine)
    torch.manual_seed(CFG["training_seed"])
    rng = random.Random(CFG["training_seed"])
    for batch, a, b in zip(train_data, train[::2], train[1::2], strict=True):
        if batch.ids != [a["request_id"], b["request_id"]] or a["pair_id"] != b["pair_id"]:
            raise ValueError("Batch must contain one complete pair")
        obj.pair_weights[tuple(batch.ids)] = weights[a["pair_id"]]
    reference = score.read_jsonl(OLD / "steps.jsonl")
    steps, history = [], []
    print(name, "training", flush=True)
    completed = (folder / "scores.json").is_file()
    if completed:
        history = score.read_jsonl(folder / "epochs.jsonl")
        steps = score.read_jsonl(folder / "steps.jsonl")
        if len(history) != CFG["epochs"] + 1 or len(steps) != len(reference):
            raise ValueError("Incomplete cached training")
    for epoch in ([] if completed else range(CFG["epochs"] + 1)):
        if epoch:
            order = list(train_data)
            rng.shuffle(order)
            for b in order:
                if reference[len(steps)]["requests"] != b.ids:
                    raise ValueError("Training order differs from Phase 1")
                row = obj.step(b)
                row.update(step=len(steps)+1, epoch=epoch, pair_weight=obj.pair_weights[tuple(b.ids)])
                steps.append(row)
            save_rows(folder / "steps.jsonl", steps)
            obj.save(folder / f"epoch_{epoch}.safetensors")
        history.append(dict(epoch=epoch, train_ce=evaluate_ce(obj, train_data),
                            validation_ce=evaluate_ce(obj, val_data),
                            mean_step_loss=mean(r["weighted_ce"] for r in steps if r["epoch"] == epoch)
                            if epoch else None))
        save_rows(folder / "epochs.jsonl", history)
        print(name, history[-1], flush=True)

    ckpt = folder / f"epoch_{CFG['epochs']}.safetensors"
    obj.load(ckpt)
    if abs(evaluate_ce(obj, val_data) - history[-1]["validation_ce"]) > 1e-4:
        raise ValueError("Reload failed")
    if not completed:
        rows = predict(engine, articles, val, CFG, name, adapter=obj)
        save_rows(folder / "predictions.jsonl", rows)
        feedback.evaluate(rows, folder / "scores.json")

    rows = checked(folder / "predictions.jsonl", val)
    result = student_result(rows, read(folder / "scores.json"))
    result.update(**history[-1], target="m3" if name == "E2" else "multi", cached=False,
                  checkpoint_sha256=digest(ckpt.read_bytes()), resumed_scores=completed, seconds=None if completed else perf_counter()-start,
                  audit=dict(**obj.audit(), steps=len(steps),
                             grad_range=[min(s["grad_norm"] for s in steps), max(s["grad_norm"] for s in steps)],
                             base_trainable=sum(p.numel() for p in engine.model.parameters() if p.requires_grad),
                             base_gradients=sum(p.grad is not None for p in engine.model.parameters())))
    write_metadata(folder / "result.json", result)
    print(name, result["metrics"], flush=True)
    return result


def main():
    articles, train, val = inputs()
    selection, selected = targets(articles, train)
    if selection != read(OUT / "selection.json") or selected != checked(OUT / "selected.jsonl", train):
        raise ValueError("Run the selection step with the current candidates first")
    students = cached_students(val)
    engine = load_generator()
    feedback = Feedback(engine.tokenizer, articles)
    obj = new_strategy(engine)
    ones = {r["request_id"]: 1.0 for r in train + val}
    original = obj.prepare_batches(articles, checked(OLD / "teacher.jsonl", train), ones)
    multi = batches_with_targets(obj, original, selected)
    validation = obj.prepare_batches(articles, checked(OLD / "m3.jsonl", val), ones)
    for name in ("E2", "E3", "E4"):
        path = OUT / name / "result.json"
        if path.exists():
            students[name] = read(path)
            continue
        students[name] = train_one(name, engine, feedback, articles, train, val,
                                   original if name == "E2" else multi, validation, selection["weights"][name])
    write_metadata(OUT / "summary.json", dict(
        fixed_epoch=CFG["epochs"], students=students, gpu=torch.cuda.get_device_name(),
        peak_allocated_bytes=torch.cuda.max_memory_allocated(), torch=torch.__version__,
        transformers=transformers.__version__, validation_ce_target="Phase 1 M3 validation summaries"))


if __name__ == "__main__":
    main()
