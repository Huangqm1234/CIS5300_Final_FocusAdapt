import platform
import random
import shutil
from statistics import mean
from time import perf_counter

import torch
import transformers

from .core import aligned, digest, load_generator, prepare, save_rows, score, write_metadata
from .feedback import Feedback, summarize, teacher_weights
from .generate import arguments, predict
from .optimization import create_optimizer


@torch.no_grad()
def evaluate_ce(strategy, batches):
    return mean(v for b in batches for v in strategy.losses(b)[0].tolist())


def run(cfg, out):
    start = perf_counter()
    articles, train, val = prepare(cfg, out)
    teacher = aligned(score.read_jsonl(out / "teacher.jsonl"), train)
    m3 = aligned(score.read_jsonl(out / "m3.jsonl"), val)
    strong = aligned(score.read_jsonl(out / "strong_v2.jsonl"), val)
    engine = load_generator()
    feedback = Feedback(engine.tokenizer, articles)
    strategy = create_optimizer(engine, cfg)
    generator = random.Random(cfg["training_seed"])
    torch.manual_seed(cfg["training_seed"])
    ckpts = out / "checkpoints"
    ckpts.mkdir(exist_ok=True)

    def assess(name, rows):
        result = feedback.evaluate(rows, out / f"{name}.scores.json")
        metrics = summarize(rows, result)
        print(name, metrics, flush=True)
        return metrics, result

    teacher_stats, report = assess("teacher", teacher)
    weights = teacher_weights(report)
    write_metadata(out / "weights.json", weights)
    summary = {"teacher_train": teacher_stats, "validation": {}}
    for name, rows in (("strong_v2", strong), ("m3", m3)):
        summary["validation"][name] = assess(name, rows)[0]

    train_data = strategy.prepare_batches(articles, teacher, weights)
    val_data = strategy.prepare_batches(articles, m3, {r["request_id"]: 1.0 for r in val})
    steps, history = [], []
    for epoch in range(cfg["epochs"] + 1):
        if epoch:
            order = list(train_data)
            generator.shuffle(order)
            for b in order:
                row = dict(epoch=epoch, step=len(steps) + 1, **strategy.step(b))
                steps.append(row)
                save_rows(out / "steps.jsonl", steps)
                print(row, flush=True)

        name = f"soft_{epoch}"
        strategy.save(ckpts / f"{name}.safetensors")
        train_ce = evaluate_ce(strategy, train_data)
        validation_ce = evaluate_ce(strategy, val_data)
        print(f"Epoch {epoch}: train CE {train_ce:.5f}, validation CE {validation_ce:.5f}", flush=True)
        predictions = predict(engine, articles, val, cfg, name, strategy)
        save_rows(out / f"{name}.jsonl", predictions)
        metrics, _ = assess(name, predictions)
        history.append(dict(epoch=epoch, train_ce=train_ce, validation_ce=validation_ce,
                            mean_step_loss=mean(s["weighted_ce"] for s in steps if s["epoch"] == epoch)
                            if epoch else None, **metrics))
        save_rows(out / "epochs.jsonl", history)

    best = max(history[1:], key=lambda h: (h["selection_score"], -h["validation_ce"], -h["epoch"]))
    best_path = ckpts / "best.safetensors"
    shutil.copyfile(ckpts / f"soft_{best['epoch']}.safetensors", best_path)
    strategy.load(best_path)
    if abs(evaluate_ce(strategy, val_data) - best["validation_ce"]) > 1e-4:
        raise AssertionError("Validation loss changed after checkpoint reload")
    summary["validation"].update(soft_untrained=history[0], soft_trained=best)
    summary["generated_token_reduction_pct"] = 100 * (
        1 - best["generated_tokens"] / summary["validation"]["m3"]["generated_tokens"])
    model = engine.model
    summary["audit"] = dict(
        base_parameters=sum(p.numel() for p in model.parameters()),
        base_trainable=sum(p.numel() for p in model.parameters() if p.requires_grad),
        base_gradients=sum(p.grad is not None for p in model.parameters()),
        **strategy.audit(),
        min_grad_norm=min(s["grad_norm"] for s in steps), max_grad_norm=max(s["grad_norm"] for s in steps),
        steps=len(steps), checkpoint_sha256=digest(best_path.read_bytes()), reload_ce_checked=True,
        python=platform.python_version(), torch=torch.__version__, transformers=transformers.__version__,
        gpu=torch.cuda.get_device_name(), peak_allocated_bytes=torch.cuda.max_memory_allocated(),
        training_and_evaluation_seconds=perf_counter()-start)
    write_metadata(out / "summary.json", summary)
    print(summary, flush=True)


if __name__ == "__main__":
    run(*arguments())
