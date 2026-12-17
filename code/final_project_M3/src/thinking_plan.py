from time import perf_counter

from .common import digest

PLANNING_DECODING = dict(do_sample=True, temperature=0.6, top_p=0.95, top_k=20,
                         num_beams=1, repetition_penalty=1.0)
PLANNING_SEED = 0


def split_plan(tokenizer, token_ids):
    end = tokenizer.convert_tokens_to_ids("</think>")
    boundaries = [i + 1 for i, token in enumerate(token_ids) if token == end]
    if not boundaries:
        return tokenizer.decode(token_ids, skip_special_tokens=True), "", False
    boundary = boundaries[-1]
    return (tokenizer.decode(token_ids[:boundary], skip_special_tokens=True),
            tokenizer.decode(token_ids[boundary:], skip_special_tokens=True), True)


def generate_plan(generator, messages, cap):
    from transformers import GenerationConfig

    tokenizer, torch = generator.tokenizer, generator.torch
    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                          enable_thinking=True)
    inputs = tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to(generator.device)
    input_count = inputs["input_ids"].shape[-1]
    if input_count + cap > generator.model.config.max_position_embeddings:
        raise ValueError("Source plus planning cap exceeds context; no source is truncated")
    config = GenerationConfig(**PLANNING_DECODING, max_new_tokens=cap,
                              eos_token_id=generator.model.generation_config.eos_token_id,
                              pad_token_id=tokenizer.pad_token_id)
    torch.manual_seed(PLANNING_SEED)
    torch.cuda.synchronize(generator.device)
    started = perf_counter()
    with torch.inference_mode():
        output = generator.model.generate(**inputs, generation_config=config)
    torch.cuda.synchronize(generator.device)
    elapsed = perf_counter() - started
    token_ids = output[0, input_count:].tolist()
    reasoning, plan, closed = split_plan(tokenizer, token_ids)
    eos = config.eos_token_id if isinstance(config.eos_token_id, list) else [config.eos_token_id]
    finished = bool(token_ids and token_ids[-1] in eos)
    return plan, {
        "prompt_sha256": digest(prompt.encode()), "input_tokens": input_count,
        "generated_token_ids": token_ids, "generated_tokens": len(token_ids),
        "raw_generated_text": tokenizer.decode(token_ids, skip_special_tokens=False),
        "decoded_body_before_strip": plan, "reasoning": reasoning,
        "thinking_closed": closed, "plan_complete": closed and finished,
        "cap_hit": len(token_ids) >= cap, "finish_reason": "eos" if finished else "safety_cap",
        "inference_seconds": elapsed, "enable_thinking": True,
        "decoding": PLANNING_DECODING, "seed": PLANNING_SEED,
    }
