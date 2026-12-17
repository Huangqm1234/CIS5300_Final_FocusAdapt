import fcntl
import json
from pathlib import Path

from .common import PROJECT_ROOT, PREDICTION_FIELDS, atomic_write, digest, utc_now, write_metadata
from .generation import Generator, check_model_config
from .score import read_jsonl, validate_inputs
from .simple_baseline import body_diagnostics, generate_request, prompt_template, section_plan
from . import token_budget


def run_identity(config, split, data_root, requests, output, mode="legacy"):
    local_dir = (PROJECT_ROOT / config["local_dir"]).resolve()
    version, system, template = prompt_template(mode)

    implementation = b"".join(path.read_bytes() for path in sorted(Path(__file__).parent.glob("*.py")))
    identity = {
        "model_id": config["model_id"], "model_revision": config["revision"], "local_model_path": str(local_dir),
        "tokenizer_id": config["model_id"], "tokenizer_revision": config["revision"],
        "model_config": config, "split": split, "output_path": str(output.resolve()),
        "selected_request_ids": [r["request_id"] for r in requests],
        "input_sha256": {name: digest((Path(data_root) / split / name).read_bytes())
                         for name in ("articles.jsonl", "requests.jsonl")},
        "tokenizer_sha256": {name: digest((local_dir / name).read_bytes())
                             for name in ("tokenizer.json", "tokenizer_config.json")},
        "mode": mode, "prompt_version": version,
        "prompt_sha256": digest((system + "\n" + template).encode()),
        "implementation_sha256": digest(implementation),
        "budget_helper_sha256": digest(Path(token_budget.__file__).read_bytes()),
        "safety_cap_rule": ("min(target - encode(separator + heading) - margin, "
                            "B - encode(actual_prefix + current_fixed + future_fixed) - "
                            "(margin + 1) * future_topics - margin)" if mode == "strict"
                            else "max(64, 2 * section_target_tokens)"),
        "boundary_margin_tokens": token_budget.BOUNDARY_MARGIN if mode == "strict" else 0,
        "sentence_early_stopping": False,
        "cleanup": "decode generated tokens only, skip special tokens, strip outer whitespace; no other edits",
        "section_separator": "\n\n", "add_special_tokens_for_counting": False,
    }
    fingerprint = digest(json.dumps(identity, sort_keys=True).encode())
    return identity, fingerprint


def prepare_output(output, identity, fingerprint, requests, articles, tokenizer, resume):
    
    metadata_path = output.with_suffix(output.suffix + ".meta.json")
    if (output.exists() or metadata_path.exists()) and not resume:
        raise ValueError("Output/provenance already exists; use --resume with the same configuration or a new path")
    if resume:
        if not metadata_path.exists():
            raise ValueError("Cannot resume without run provenance metadata")
        metadata = json.loads(metadata_path.read_text())
        if metadata.get("identity") != identity or metadata.get("run_fingerprint") != fingerprint:
            raise ValueError("Resume provenance mismatch: model/config/prompt/source/selection/output differs")
        records = read_jsonl(output) if output.exists() else []
        if records:
            validate_inputs(records, [])
        if [r["request_id"] for r in records] != [r["request_id"] for r in requests[:len(records)]]:
            raise ValueError("Resume output must be an exact request-order prefix, without duplicates or foreign IDs")
        for record, request in zip(records, requests, strict=False):
            if any(record[key] != request[key] for key in PREDICTION_FIELDS):
                raise ValueError("Resume prediction/request metadata mismatch")
            audit = record.get("generation_metadata", {})
            if audit.get("run_fingerprint") != fingerprint:
                raise ValueError("Resume record has incompatible run provenance")
            mode = identity.get("mode", "legacy")
            if audit.get("mode", "legacy") != mode:
                raise ValueError("Resume prediction mode mismatch")
            plans = section_plan(request, articles[request["doc_id"]], tokenizer, mode)
            if list(record["topic_sections"]) != request["required_topic_ids"]:
                raise ValueError("Resume sections are missing or out of source order")
            if record["generated_text"] != "\n\n".join(record["topic_sections"].values()):
                raise ValueError("Resume answer does not match the exact section concatenation")
            if audit.get("actual_output_tokens") != len(tokenizer.encode(record["generated_text"], add_special_tokens=False)):
                raise ValueError("Resume output token count mismatch")
            prefix = ""
            for index, plan in enumerate(plans):
                future = [p["heading"] for p in plans[index + 1:]]
                context = f"{request['request_id']}/{plan['topic_id']}"
                if mode == "strict":
                    plan.update(token_budget.body_allowance(tokenizer, request["budget_tokens"],
                                plan["target_tokens"], prefix, plan["heading"], future, context))
                section = record["topic_sections"][plan["topic_id"]]
                detail = audit.get("topics", {}).get(plan["topic_id"], {})
                if (any(detail.get(key) != value for key, value in plan.items())
                        or not section.startswith(plan["heading"])
                        or detail.get("actual_section_tokens") != len(tokenizer.encode(section, add_special_tokens=False))):
                    raise ValueError("Resume section allocation/heading/token count mismatch")
                raw = detail.get("raw_generated_text", "")
                if "<think>" in raw or "</think>" in raw:
                    raise ValueError("Resume output contains thinking tokens")
                token_ids = detail.get("generated_token_ids")
                if (not isinstance(token_ids, list) or detail.get("generated_tokens") != len(token_ids)
                        or section != plan["heading"] + tokenizer.decode(token_ids, skip_special_tokens=True).strip()):
                    raise ValueError("Resume section does not match its generated token IDs")
                prefix += ("\n\n" if prefix else "") + section
                if mode == "strict":
                    actual = token_budget.check_completion(tokenizer, prefix, request["budget_tokens"], future, context)
                    body = tokenizer.decode(token_ids, skip_special_tokens=True).strip()
                    expected = body_diagnostics(body, plan["label"])
                    expected.update(assembled_output_tokens=actual, cap_hit=len(token_ids) >= plan["generation_cap"])
                    if (len(token_ids) > plan["generation_cap"]
                            or any(detail.get(key) != value for key, value in expected.items())
                            or raw != tokenizer.decode(token_ids, skip_special_tokens=False)
                            or detail.get("body_tokens") != token_budget.count_tokens(tokenizer, body)):
                        raise ValueError("Resume strict cap/count/diagnostic/raw-token mismatch")
    else:
        records = []
        metadata = {"identity": identity, "run_fingerprint": fingerprint, "created_at_utc": utc_now(), "attempts": []}
    return records, metadata, metadata_path


def run_generation(output, requests, articles, tokenizer, config, identity, fingerprint, resume=False):
    from .runtime import environment_info

    if output.resolve().is_relative_to(PROJECT_ROOT / "outputs/simple_baseline/qwen3_1_7b"):
        raise ValueError("Historical v1 artifact directory is read-only; choose a new output directory")
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.with_suffix(output.suffix + ".lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError("Another process is already writing this output") from error
        records, metadata, metadata_path = prepare_output(output, identity, fingerprint, requests, articles, tokenizer, resume)
        if len(records) == len(requests):
            metadata.update(status="complete", completed_requests=len(records))
            write_metadata(metadata_path, metadata)
            print(f"Already complete: {len(records)} requests; no model loaded")
            return
        attempt = {"started_at_utc": utc_now(), "environment": environment_info(), "resumed_requests": len(records)}
        metadata["attempts"].append(attempt)
        metadata.update(status="running", completed_requests=len(records))
        write_metadata(metadata_path, metadata)
        generator = None
        try:
            local_dir, decoding = check_model_config(config)
            generator = Generator(local_dir, tokenizer, decoding, require_bf16=config.get("model_id") == "Qwen/Qwen3-4B")
            attempt.update(dtype=generator.dtype, device=str(generator.device), decoding=decoding)
            for request in requests[len(records):]:
                record = generate_request(request, articles[request["doc_id"]], tokenizer, generator, fingerprint,
                                          identity.get("mode", "legacy"))
                records.append(record)
                atomic_write(output, "".join(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n" for row in records))
                metadata["completed_requests"] = len(records)
                write_metadata(metadata_path, metadata)
                audit = record["generation_metadata"]
                print(f"{len(records)}/{len(requests)} {request['request_id']} tokens={audit['actual_output_tokens']} "
                      f"budget={request['budget_tokens']} caps={sum(d['cap_hit'] for d in audit['topics'].values())}", flush=True)
            metadata["status"] = "complete"
        except BaseException as error:
            metadata["status"] = "failed"
            attempt["error"] = f"{type(error).__name__}: {error}"
            raise
        finally:
            if hasattr(generator, "runtime_metrics"):
                attempt["runtime"] = generator.runtime_metrics()
            attempt["finished_at_utc"] = utc_now()
            write_metadata(metadata_path, metadata)
