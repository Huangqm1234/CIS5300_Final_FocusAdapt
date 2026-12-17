import argparse
import json
from pathlib import Path

import yaml

from scripts import simple_baseline as simple, pure_strong, pure_strong_v2
from scripts.budget_requests import BUDGETS, derive_requests
from scripts.score import PROJECT_ROOT, load_output_tokenizer


def load_requests(data_root, split, budget, max_pairs):
    articles, requests = simple.load_inputs(data_root, split)

    if budget not in {r["budget_tokens"] for r in requests}:
        requests = derive_requests(requests)
    requests = simple.select_pairs([r for r in requests if r["budget_tokens"] == budget], max_pairs)
    if not requests:
        raise ValueError("No requests for the selected budget")
    return articles, requests


def main(kind):
    parser = argparse.ArgumentParser(description=__doc__)
    if kind == "strong":
        parser.add_argument("--variant", choices=("v1", "v2"), default="v2")
    parser.add_argument("--model-config", type=Path, default=PROJECT_ROOT / "configs/model_qwen3_4b.yaml")
    parser.add_argument("--data-root", type=Path, default=PROJECT_ROOT / "data")
    parser.add_argument("--split", choices=("dev", "test"), required=True)
    parser.add_argument("--budget", type=int, choices=BUDGETS, required=True)
    parser.add_argument("--max-pairs", type=int)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--dry-run", action="store_true", help="Preview prompts using local tokenizer; no model inference")
    args = parser.parse_args()
    try:
        config = yaml.safe_load(args.model_config.read_text())
        if config["model_id"] != "Qwen/Qwen3-4B" or config["revision"] != simple.MODEL_REGISTRY["Qwen/Qwen3-4B"]:
            raise ValueError("This submission requires the pinned Qwen3-4B")
        articles, requests = load_requests(args.data_root, args.split, args.budget, args.max_pairs)
        local = (PROJECT_ROOT / config["local_dir"]).resolve()
        tokenizer, _ = load_output_tokenizer(local, config)
        method = simple if kind == "simple" else {"v1": pure_strong, "v2": pure_strong_v2}[args.variant]
        if args.dry_run:
            request = requests[0]
            article = articles[request["doc_id"]]
            prompts = ([simple.build_messages(request, article, plan, "strict")
                        for plan in simple.section_plan(request, article, tokenizer, "strict")]
                       if kind == "simple" else [method.build_messages(request, article)])
            print(json.dumps({"requests": len(requests), "request_id": request["request_id"],
                              "calls_per_request": len(prompts), "prompts": prompts}, indent=2))
            return
        if args.output is None:
            raise ValueError("--output is required unless --dry-run is used")
        local, decoding = simple.check_model_config(config)
        output = args.output
        if output.exists() or output.with_suffix(output.suffix + ".meta.json").exists():
            raise ValueError("Choose a new output path; frozen artifacts must not be overwritten")
        identity, fingerprint = simple.run_identity(config, args.split, args.data_root, requests, output, "strict")
        if kind == "simple":
            simple.run_generation(output, requests, articles, tokenizer, config, identity, fingerprint)
            return
        for key in ("boundary_margin_tokens", "section_separator"):
            identity.pop(key)
        identity.update(method=method.METHOD, mode=method.METHOD, prompt_version=method.METHOD,
                        prompt_sha256=simple.digest((method.SYSTEM_PROMPT + "\n" + method.USER_TEMPLATE).encode()),
                        implementation_sha256=simple.digest(Path(method.__file__).read_bytes()),
                        cleanup="skip special tokens only; no stripping", safety_cap_rule="B-3",
                        generation_calls_per_request=1, sentence_early_stopping=False)
        fingerprint = simple.digest(json.dumps(identity, sort_keys=True).encode())
        output.parent.mkdir(parents=True, exist_ok=True)
        meta_path = output.with_suffix(output.suffix + ".meta.json")
        metadata = dict(identity=identity, run_fingerprint=fingerprint, status="running", completed_requests=0)
        simple.write_metadata(meta_path, metadata)
        try:
            generator = simple.Generator(local, tokenizer, decoding, require_bf16=True)
            records = []
            for request in requests:
                records.append(method.generate_request(request, articles[request["doc_id"]],
                                                       tokenizer, generator, fingerprint))
                simple.atomic_write(output, "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records))
                metadata["completed_requests"] = len(records)
                print(f"{len(records)}/{len(requests)} {request['request_id']}", flush=True)
            metadata.update(status="complete", dtype=generator.dtype, runtime=generator.runtime_metrics())
        except BaseException:
            metadata["status"] = "failed"
            raise
        finally:
            simple.write_metadata(meta_path, metadata)
    except (ValueError, OSError, RuntimeError) as error:
        parser.exit(2, f"Baseline error: {error}\n")
