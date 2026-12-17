import json
from time import perf_counter

from .common import PROJECT_ROOT, digest

MODEL_ID = "Qwen/Qwen3-1.7B"


MODEL_REVISION = "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"


MODEL_REGISTRY = {
    MODEL_ID: MODEL_REVISION,
    "Qwen/Qwen3-4B": "1cfa9a7208912126459214e8b04321603b3df60c",
}


TOKENIZER_SHA256 = {
    "tokenizer.json": "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4",
    "tokenizer_config.json": "d5d09f07b48c3086c508b30d1c9114bd1189145b74e982a265350c923acd8101",
}


def check_model_config(config):
    if (config["model_id"] not in MODEL_REGISTRY
            or config["revision"] != MODEL_REGISTRY[config["model_id"]]):
        raise ValueError("Baseline requires an exact registered Qwen3 checkpoint revision")
    decoding = {key: config["generation"][key] for key in ("do_sample", "num_beams", "repetition_penalty")}
    if config["enable_thinking"] or decoding != {"do_sample": False, "num_beams": 1, "repetition_penalty": 1.0}:
        raise ValueError("Baseline requires non-thinking greedy decoding with repetition_penalty=1.0")
    local_dir = (PROJECT_ROOT / config["local_dir"]).resolve()
    metadata = json.loads((local_dir / "model_metadata.json").read_text())
    if (metadata.get("repo_id") != config["model_id"] or metadata.get("revision") != config["revision"]
            or metadata.get("download_status") != "complete"):
        raise ValueError("Local checkpoint provenance/revision does not match the complete pinned model")
    for name, expected in TOKENIZER_SHA256.items():
        if digest((local_dir / name).read_bytes()) != expected:
            raise ValueError(f"Pinned tokenizer asset mismatch: {name}")
    return local_dir, decoding


class Generator:
    def __init__(self, local_dir, tokenizer, decoding, require_bf16=False):
        import torch
        from transformers import AutoModelForCausalLM

        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable; run inside a Slurm GPU allocation. CPU generation is disabled")
        self.torch, self.tokenizer, self.decoding = torch, tokenizer, decoding
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported(including_emulation=False) else torch.float16
        if require_bf16 and (dtype != torch.bfloat16 or torch.cuda.device_count() != 1):
            raise RuntimeError("4B scaling requires exactly one native BF16 GPU")
        if require_bf16:
            torch.cuda.reset_peak_memory_stats()
        started = perf_counter()
        self.model = AutoModelForCausalLM.from_pretrained(
            local_dir, local_files_only=True, trust_remote_code=False, dtype=dtype, device_map={"": 0}
        ).eval()
        if any(t.device.type != "cuda" for t in list(self.model.parameters()) + list(self.model.buffers())):
            raise RuntimeError("GPU-only generation required: model has CPU/offloaded tensors")
        self.device = self.model.get_input_embeddings().weight.device
        self.dtype = str(dtype)
        if require_bf16:
            torch.cuda.synchronize(self.device)
        self.load_seconds = perf_counter() - started

    def runtime_metrics(self):
        t = self.torch
        return {"load_seconds": self.load_seconds,
                "peak_allocated_bytes": t.cuda.max_memory_allocated(self.device),
                "peak_reserved_bytes": t.cuda.max_memory_reserved(self.device),
                "attention_backend": self.model.config._attn_implementation,
                "gpu_uuid": str(t.cuda.get_device_properties(self.device).uuid)}

    def generate_body(self, messages, cap):
        from transformers import GenerationConfig

        prompt = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
        if not prompt.endswith("<think>\n\n</think>\n\n"):
            raise RuntimeError("Qwen template did not disable thinking")
        inputs = self.tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to(self.device)
        input_count = inputs["input_ids"].shape[-1]
        if input_count + cap > self.model.config.max_position_embeddings:
            raise ValueError("Full source prompt plus safety cap exceeds model context; no input is truncated")
        generation = GenerationConfig(**self.decoding, max_new_tokens=cap,
                                      eos_token_id=self.model.generation_config.eos_token_id,
                                      pad_token_id=self.tokenizer.pad_token_id)
        self.torch.cuda.synchronize(self.device)
        started = perf_counter()
        with self.torch.inference_mode():
            output = self.model.generate(**inputs, generation_config=generation)
        self.torch.cuda.synchronize(self.device)
        elapsed = perf_counter() - started
        new_tokens = output[0, input_count:].tolist()
        raw = self.tokenizer.decode(new_tokens, skip_special_tokens=False)
        if "<think>" in raw or "</think>" in raw:
            raise RuntimeError("Generated thinking tokens detected; request was not checkpointed")
        decoded = self.tokenizer.decode(new_tokens, skip_special_tokens=True)
        eos = generation.eos_token_id
        eos = eos if isinstance(eos, list) else [eos]
        return decoded.strip(), {
            "prompt_sha256": digest(prompt.encode()), "input_tokens": input_count,
            "generated_token_ids": new_tokens, "generated_tokens": len(new_tokens),
            "raw_generated_text": raw, "decoded_body_before_strip": decoded,
            "cap_hit": len(new_tokens) >= cap,
            "finish_reason": "eos" if new_tokens and new_tokens[-1] in eos else "safety_cap",
            "inference_seconds": elapsed,
        }
