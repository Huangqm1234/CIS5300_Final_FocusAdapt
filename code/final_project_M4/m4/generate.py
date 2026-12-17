import argparse
import sys
from pathlib import Path
from time import perf_counter

import torch
from transformers import GenerationConfig
from final_project_M3.src import plan_generate, strong_v2, strong_baseline, thinking_plan
from final_project_M3.src.common import PREDICTION_FIELDS, digest
from final_project_M3.src.token_budget import check_completion
from .core import ROOT, aligned, load_generator, prepare, read_yaml, save_rows, score


def render(tokenizer, messages, thinking=False):
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                         enable_thinking=thinking)
    if not thinking and not text.endswith("<think>\n\n</think>\n\n"):
        raise ValueError("Thinking was not disabled")
    return text


def trim(ids, eos):
    return ids[:next((i + 1 for i, token in enumerate(ids) if token in eos), len(ids))]


@torch.inference_mode()
def decode(engine, messages, cap, *, thinking=False, adapter=None):
    tok, model = engine.tokenizer, engine.model
    prompts = [render(tok, m, thinking) for m in messages]
    inputs = tok(prompts, add_special_tokens=False, padding=True, return_tensors="pt").to(engine.device)
    if adapter is not None:
        inputs = adapter.condition(**inputs)
    width = inputs["attention_mask"].shape[1]
    if width + cap > model.config.max_position_embeddings:
        raise ValueError("Prompt exceeds context")
    eos = model.generation_config.eos_token_id
    eos = eos if isinstance(eos, list) else [eos]
    params = thinking_plan.PLANNING_DECODING if thinking else engine.decoding
    config = GenerationConfig(**params, max_new_tokens=cap, eos_token_id=eos, pad_token_id=tok.pad_token_id)
    if thinking:
        torch.manual_seed(thinking_plan.PLANNING_SEED)
    start = perf_counter()
    output = model.generate(**inputs, generation_config=config)

    tokens = output[:, width if "input_ids" in inputs else 0:].tolist()
    lengths = inputs["attention_mask"].sum(1).tolist()
    print(f"{len(messages)} prompts, width {width}, {len(tokens[0])} steps, "
          f"{perf_counter()-start:.1f}s", file=sys.stderr, flush=True)
    results = []
    for ids, prompt, length in zip(tokens, prompts, lengths, strict=True):
        ids = trim(ids, eos)
        if not ids or len(ids) > cap:
            raise ValueError("Bad continuation length")
        info = dict(input_tokens=length, generated_tokens=len(ids), enable_thinking=thinking,
                    prompt_sha256=digest(prompt.encode()), generation_cap=cap,
                    finish_reason="eos" if ids[-1] in eos else "cap")
        if thinking:
            _, text, closed = thinking_plan.split_plan(tok, ids)
            info.update(thinking_closed=closed, plan_complete=closed and ids[-1] in eos)
        else:
            text = tok.decode(ids, skip_special_tokens=True)
            if any(tag in tok.decode(ids, skip_special_tokens=False) for tag in ("<think>", "</think>")):
                raise ValueError("Unexpected thinking")
            info["generated_token_ids"] = ids
        results.append((text, info))
    return results


def predict(engine, articles, requests, cfg, method, adapter=None, path=None):
    tok, size = engine.tokenizer, cfg["generation_batch"]
    rows = score.read_jsonl(path) if path and path.exists() else []
    aligned(rows, requests[:len(rows)])
    if any(r["method"] != method for r in rows):
        raise ValueError("Method mismatch")
    for start in range(len(rows), len(requests), size):
        batch = requests[start:start+size]
        print(method, start, "/", len(requests), file=sys.stderr, flush=True)
        if method == "m3":
            prompts = plan_generate.load_prompts()

            def template(r, plan=None):
                return plan_generate.build_messages(r, articles[r["doc_id"]], tok,
                                                    prompts, cfg["plan_cap"], plan)

            plans = decode(engine, [template(r) for r in batch], cfg["plan_cap"], thinking=True)
            messages = [template(r, p[0]) for r, p in zip(batch, plans, strict=True)]
        else:
            messages = [strong_v2.build_messages(r, articles[r["doc_id"]]) for r in batch]
        outputs = decode(engine, messages, strong_baseline.generation_cap(cfg["budget"]), adapter=adapter)
        for i, (request, (text, info)) in enumerate(zip(batch, outputs, strict=True)):
            info["output_tokens"] = check_completion(tok, text, cfg["budget"], [], request["request_id"])
            row = {k: request[k] for k in PREDICTION_FIELDS}
            row.update(method=method, generated_text=text, generation_metadata=info)
            if method == "m3":
                row["plan"], row["planning_metadata"] = plans[i]
            rows.append(row)
        if path:
            save_rows(path, rows)
    return aligned(rows, requests)


def arguments():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=ROOT / "phase1.yaml")
    parser.add_argument("--out", type=Path, default=ROOT / "results")
    args = parser.parse_args()
    return read_yaml(args.config), args.out


if __name__ == "__main__":
    cfg, out = arguments()
    articles, train, validation = prepare(cfg, out)
    engine = load_generator()
    for name, rows, method in [("teacher", train, "m3"), ("m3", validation, "m3"),
                               ("strong_v2", validation, "strong_v2")]:
        predict(engine, articles, rows, cfg, method, path=out / f"{name}.jsonl")
