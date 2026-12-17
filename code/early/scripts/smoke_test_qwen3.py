import argparse
import importlib.metadata
import json
import os
import platform
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

import torch
import yaml
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, GenerationConfig

PROJECT_ROOT = Path(__file__).resolve().parents[1]
GIB = 2**30


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")


def environment_info():
    packages = {}
    for name in ("torch", "transformers", "accelerate", "huggingface_hub", "safetensors", "PyYAML", "bitsandbytes"):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    gpus = []
    for index in range(torch.cuda.device_count()):
        with torch.cuda.device(index):
            free, total = torch.cuda.mem_get_info()
            gpus.append({
                "index": index,
                "name": torch.cuda.get_device_name(index),
                "total_memory_bytes": total,
                "free_memory_bytes": free,
                "compute_capability": list(torch.cuda.get_device_capability(index)),
                "bf16_supported": torch.cuda.is_bf16_supported(including_emulation=False),
            })
    return {
        "recorded_at_utc": datetime.now(timezone.utc).isoformat(),
        "hostname": platform.node(),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "python_executable": sys.executable,
        "python_prefix": sys.prefix,
        "packages": packages,
        "cuda_available": torch.cuda.is_available(),
        "torch_cuda_version": torch.version.cuda,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "gpus": gpus,
        "disk_free_bytes": shutil.disk_usage(PROJECT_ROOT).free,
    }


def select_precision(gpus, weight_bytes, model_config):
    dtype = torch.bfloat16 if all(gpu["bf16_supported"] for gpu in gpus) else torch.float16

    max_memory = {gpu["index"]: max(0, gpu["free_memory_bytes"] - 2 * GIB) for gpu in gpus}
    available = sum(max_memory.values())
    max_memory["cpu"] = 0
    if available >= weight_bytes:
        return dtype, None, max_memory


    embedding_bytes = model_config["vocab_size"] * model_config["hidden_size"] * 2
    if not model_config["tie_word_embeddings"]:
        embedding_bytes *= 2
    quantized_bytes = (weight_bytes - embedding_bytes) // 4 + embedding_bytes
    if available < quantized_bytes:
        raise RuntimeError("Insufficient free GPU memory even for 4-bit loading with runtime headroom.")

    import bitsandbytes as bnb


    for gpu in gpus:
        device = torch.device("cuda", gpu["index"])
        layer = bnb.nn.Linear4bit(64, 64, bias=False, compute_dtype=dtype, quant_type="nf4").to(device)
        with torch.inference_mode():
            layer(torch.zeros(1, 64, device=device, dtype=dtype))
        del layer
    quantization = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=dtype,
        bnb_4bit_use_double_quant=True,
    )
    return dtype, quantization, max_memory


def run_smoke_test(local_dir, config, environment, result):
    if not environment["cuda_available"]:
        raise RuntimeError("CUDA is unavailable. Run inside a Slurm GPU allocation; CPU inference is disabled.")

    metadata = json.loads((local_dir / "model_metadata.json").read_text())
    if metadata["download_status"] != "complete":
        raise RuntimeError("The local download is incomplete. Rerun scripts/download_qwen3.py first.")
    result["model_metadata"] = metadata
    model_config = json.loads((local_dir / "config.json").read_text())
    weight_index = json.loads((local_dir / "model.safetensors.index.json").read_text())
    dtype, quantization, max_memory = select_precision(
        environment["gpus"], weight_index["metadata"]["total_size"], model_config
    )
    result.update({
        "model_id": metadata["repo_id"],
        "revision": metadata["revision"],
        "local_model_path": str(local_dir),
        "precision": "bitsandbytes_nf4" if quantization else str(dtype).removeprefix("torch."),
        "compute_dtype": str(dtype),
        "quantization_config": quantization.to_dict() if quantization else None,
        "local_files_only": True,
        "trust_remote_code": False,
    })
    print(f"Model: {metadata['repo_id']}\nRevision: {metadata['revision']}", flush=True)
    for gpu in environment["gpus"]:
        print(f"GPU {gpu['index']}: {gpu['name']}; total {gpu['total_memory_bytes'] / GIB:.2f} GiB, "
              f"free {gpu['free_memory_bytes'] / GIB:.2f} GiB", flush=True)
    print(f"Precision: {result['precision']}", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(local_dir, local_files_only=True, trust_remote_code=False)
    model = AutoModelForCausalLM.from_pretrained(
        local_dir,
        local_files_only=True,
        trust_remote_code=False,
        torch_dtype=dtype,
        device_map="auto",
        max_memory=max_memory,
        quantization_config=quantization,
    ).eval()

    if any(tensor.device.type != "cuda" for tensor in list(model.parameters()) + list(model.buffers())):
        raise RuntimeError("Model placement includes CPU/disk; GPU-only inference is required.")
    result["device_map"] = {name: str(parameter.device) for name, parameter in model.named_parameters()}
    used_devices = sorted({parameter.device.index for parameter in model.parameters()})

    messages = [{"role": "user", "content": config["prompt"]}]
    text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=config["enable_thinking"],
    )

    if config["enable_thinking"] or not text.endswith("<think>\n\n</think>\n\n"):
        raise RuntimeError("The chat template did not disable thinking as expected.")
    inputs = tokenizer(text, return_tensors="pt", add_special_tokens=False).to(model.get_input_embeddings().weight.device)
    input_tokens = inputs["input_ids"].shape[-1]

    generation_config = GenerationConfig(
        **config["generation"],
        eos_token_id=model.generation_config.eos_token_id,
        pad_token_id=tokenizer.pad_token_id,
    )
    for device in used_devices:
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    started = perf_counter()
    with torch.inference_mode():
        generated = model.generate(**inputs, generation_config=generation_config)
    for device in used_devices:
        torch.cuda.synchronize(device)
    elapsed = perf_counter() - started
    new_tokens = generated[0, input_tokens:].tolist()
    response = tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
    raw_response = tokenizer.decode(new_tokens, skip_special_tokens=False)
    checks = {
        "non_empty_response": bool(response),
        "gpu_only": True,
        "local_checkpoint": True,
        "thinking_disabled": not config["enable_thinking"],
        "no_thinking_content": "<think>" not in raw_response and "</think>" not in raw_response,
        "generated_count_excludes_input": len(new_tokens) == generated.shape[-1] - input_tokens,
    }
    result.update({
        "prompt": config["prompt"],
        "enable_thinking": config["enable_thinking"],
        "generation": config["generation"],
        "input_token_count": input_tokens,
        "generated_token_count": len(new_tokens),
        "generated_token_ids": new_tokens,
        "inference_seconds": elapsed,
        "response": response,
        "checks": checks,
        "peak_gpu_memory_allocated_bytes": {str(device): torch.cuda.max_memory_allocated(device) for device in used_devices},
    })
    print(f"Input tokens: {input_tokens}\nGenerated tokens: {len(new_tokens)}\nInference: {elapsed:.3f} s\n\n{response}")
    if not all(checks.values()):
        raise RuntimeError(f"Smoke test verification failed: {checks}")


def main():
    config = yaml.safe_load((PROJECT_ROOT / "configs/model.yaml").read_text())
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--local-dir", type=Path, default=PROJECT_ROOT / config["local_dir"])
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / config["output_dir"])
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    environment = environment_info()
    write_json(args.output_dir / "environment.json", environment)
    result = {"status": "running", "environment": environment}

    try:
        run_smoke_test(args.local_dir.expanduser().resolve(), config, environment, result)
        result["status"] = "passed"
    except Exception as error:
        result["status"] = "failed"
        result["error"] = f"{type(error).__name__}: {error}"
        raise
    finally:
        write_json(args.output_dir / "qwen3_smoke_test.json", result)


if __name__ == "__main__":
    main()
