import traceback
from time import perf_counter, time_ns
import torch
from m4.core import load_generator
from m4.feedback import Feedback
from m4.generate import render
from .common import (CFG, OUT, ARMS, cache_id, train_dir, read, save_rows,
                     write_metadata, dataset, audit_inputs)
from .decoder import Decoder
from .evaluation import generate, tokens, assess, prepare_prefix
from .prompts import SEEDS, meta, rank, normalized, invalid


class HardPromptOptimizer:
    

    def __init__(self, decoder, articles, requests, evaluator):
        self.decoder = decoder
        self.tok = decoder.engine.tokenizer
        self.articles = articles
        self.requests = requests
        self.evaluator = evaluator
        self.titles = [articles[r["doc_id"]]["title"] for r in requests]

    def propose(self, arm, iteration, history):
        directory = OUT / arm / str(iteration)
        directory.mkdir(parents=True, exist_ok=True)
        conversation = meta(arm, history)
        context = tokens(self.tok, render(self.tok, conversation))
        path = directory/"optimizer.json"
        record = dict(input=conversation, input_tokens=len(context), samples=[])
        if path.exists():
            record = read(path)
            if record["input"] != conversation:
                raise ValueError("History changed on resume")
        chosen = [s["prompt"] for s in record["samples"] if not s["rejected"]]
        seen = {normalized(r["prompt"]) for r in history} | {normalized(t) for t in chosen}
        while len(chosen) < CFG["candidates"]:
            offset = len(record["samples"])
            if offset >= 192:
                raise RuntimeError(f"Repeated unsuitable candidates, see {path}")

            if offset >= 12:
                reminder = (" Write two short sentences in everyday English, entirely in lowercase. "
                            "Never mention any abbreviations, metrics, headings, evaluation, numerical "
                            "values, formatting, or budgets. Give concrete content and editing advice. "
                            "Start with a verb. No preamble.")
                if offset >= 96:
                    reminder = (" Only write one short sentence in lowercase, with no labels, "
                                "abbreviations, technical terms or numbers. Say how to pick the "
                                "important claims. Focus on actions the writer can take.")
                retry = [dict(role="user", content=conversation[0]["content"] + reminder)]
                context = tokens(self.tok, render(self.tok, retry))
                record.setdefault("retry_inputs", {})[str(offset)] = retry
            n = CFG["candidates"]-len(chosen)
            seed = CFG["seed"] + 100*iteration + offset
            outputs = self.decoder.generate([context]*n, CFG["sample_cap"], CFG["temperature"],
                                            share=False, seed=seed)
            for j, ids in enumerate(outputs):
                raw = self.tok.decode(ids, skip_special_tokens=True)
                text = raw.strip().strip('"“”').strip()
                length = len(tokens(self.tok, text))
                reason = invalid(text, length, seen, self.titles)
                if ids[-1] not in self.decoder.eos:
                    reason = "truncated"
                record["samples"].append(dict(seed=seed, batch_size=n, index=j, input_tokens=len(context), raw=raw, prompt=text,
                                              rejected=reason, instruction_tokens=length,
                                              generated_tokens=len(ids), generated_token_ids=ids))
                if not reason:
                    chosen.append(text)
                    seen.add(normalized(text))
            write_metadata(path, record)
        return chosen, record

    def evaluate(self, texts):
        missing = [t for t in texts if not (train_dir(t)/"predictions.jsonl").exists()]
        if missing:
            start = perf_counter()
            outputs = generate(self.decoder, self.articles, self.requests, missing)
            for text, rows in zip(missing, outputs, strict=True):
                folder = train_dir(text)
                folder.mkdir(parents=True, exist_ok=True)
                write_metadata(folder/"instruction.json", {"prompt": text})
                save_rows(folder/"predictions.jsonl", rows)
            print("generated", len(missing)*len(self.requests), "in", round(perf_counter()-start, 1), flush=True)
        records = []
        for t in texts:
            folder = train_dir(t)
            if read(folder/"instruction.json")["prompt"] != t:
                raise ValueError("Cache mismatch")
            data = assess(folder, self.requests, self.evaluator, True)
            item = dict(prompt=t, id=cache_id(t), instruction_tokens=len(tokens(self.tok, t)), **data)
            write_metadata(folder/"result.json", item)
            records.append(item)
        return records

    def step(self, arm, iteration, history):
        start = perf_counter()
        chosen, proposals = self.propose(arm, iteration, history)
        print(arm, iteration, "proposals", len(proposals["samples"]), flush=True)
        candidates = self.evaluate(chosen)
        history.extend(candidates)
        best = rank(history)[0]
        samples = proposals["samples"]
        data = dict(arm=arm, iteration=iteration, candidates=candidates, best=best,
                    optimizer_input_tokens=sum(s.get("input_tokens", proposals["input_tokens"]) for s in samples),
                    optimizer_generated_tokens=sum(r["generated_tokens"] for r in samples),
                    rejected=sum(bool(r["rejected"]) for r in samples),
                    elapsed_seconds=perf_counter()-start)
        write_metadata(OUT/arm/str(iteration)/"round.json", data)
        print(arm, iteration, "J", [round(r["metrics"]["J"],4) for r in candidates],
              "best", round(best["metrics"]["J"],4), "s", round(data["elapsed_seconds"],1), flush=True)


@torch.inference_mode()
def main():
    articles, train, val = dataset()
    audit_inputs()
    if (OUT/"summary.json").is_file():
        print("Already complete")
        return
    engine = load_generator()
    versions = [p._version for p in engine.model.parameters()]
    decoder = Decoder(engine)
    feedback = Feedback(engine.tokenizer, articles)
    selection = OUT/"locked.json"
    if not selection.exists():
        prepare_prefix(decoder, articles, train)
        optimizer = HardPromptOptimizer(decoder, articles, train, feedback)
        seeds = optimizer.evaluate(SEEDS)
        write_metadata(OUT/"seeds.json", seeds)
        histories = {arm: list(seeds) for arm in ARMS}
        for iteration in range(1, CFG["iterations"]+1):
            for arm in ARMS:
                history = histories[arm]
                path = OUT/arm/str(iteration)/"round.json"
                if path.exists():
                    history.extend(read(path)["candidates"])
                else:
                    optimizer.step(arm, iteration, history)
        winners = {arm: rank(records)[0] for arm,records in histories.items()}
        for arm, record in winners.items():
            write_metadata(OUT/arm/"best.json", record)
            (OUT/arm/"best.txt").write_text(record["prompt"]+"\n")
        write_metadata(selection, dict(winners=winners, locked_ns=time_ns()))
    if versions != [p._version for p in engine.model.parameters()] or any(
            p.requires_grad or p.grad is not None for p in engine.model.parameters()):
        raise RuntimeError("Model not frozen")
    print("locked winners, starting validation", flush=True)
    from .validation import validate
    validate(engine, decoder, feedback, articles, val, read(selection)["winners"])


if __name__ == "__main__":
    try:
        main()
    except Exception:
        log = OUT / "diagnostics"
        log.mkdir(exist_ok=True, parents=True)
        (log/f"failure_{time_ns()}.log").write_text(traceback.format_exc())
        raise
