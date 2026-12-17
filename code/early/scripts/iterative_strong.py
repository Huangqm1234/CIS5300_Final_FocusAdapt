import argparse
import fcntl
import json
from pathlib import Path
from time import perf_counter

import yaml

from scripts import strong_baseline as direct
from scripts.score import PROJECT_ROOT, load_output_tokenizer, read_jsonl, validate_inputs
from scripts.simple_baseline import (
    Generator, PREDICTION_FIELDS, atomic_write, check_model_config, digest,
    load_inputs, select_pairs, utc_now, write_metadata,
)
from scripts.token_budget import check_completion, count_tokens

RESEARCH_ROOT = PROJECT_ROOT / "outputs/strong_baseline/iterative_research"


def decoder_module(experiment):
    if experiment.get("decoder_snapshot") == "exp_022_v6":
        from scripts import constrained_decoding_exp022 as decoder
    elif experiment.get("decoder_snapshot") is None:
        from scripts import constrained_decoding as decoder
    else:
        raise ValueError("Unknown frozen decoder snapshot")
    return decoder


def select_experiment_requests(requests, experiment, max_pairs=None):
    if experiment.get("pair_ids"):
        wanted = set(experiment["pair_ids"])
        if not wanted <= {r["pair_id"] for r in requests}:
            raise ValueError("Experiment names an unknown pair")
        requests = [r for r in requests if r["pair_id"] in wanted]
    return select_pairs(requests, max_pairs)


def build_messages(request, article, experiment):
    topics = direct.required_topics(request, article)
    source_template = "[SOURCE TOPIC: {label}]\n{text}" if experiment.get("source_style") == "bracketed" else "### {label}\n{text}"
    values = dict(title=article["title"], user_request=request["user_request"],
                  source="\n\n".join(source_template.format(**t) for t in topics),
                  headings="\n".join(f"### {t['label']}" for t in topics),
                  focus=next(t["label"] for t in topics if t["topic_id"] == request["focus_topic_id"]),
                  budget=request["budget_tokens"], cap=request["budget_tokens"] - 3,
                  word_limit=request["budget_tokens"] // experiment.get("word_divisor", 2))
    return [{"role": "system", "content": experiment["system_prompt"]},
            {"role": "user", "content": experiment["user_template"].format(**values)}]


def generate_request(request, article, tokenizer, generator, experiment, fingerprint):
    started = perf_counter()
    cap = direct.generation_cap(request["budget_tokens"])
    messages = build_messages(request, article, experiment)
    if experiment.get("decoder"):
        text, audit = generator.generate_constrained(messages, cap, direct.required_topics(request, article),
                                                     request["focus_topic_id"], request["budget_tokens"], experiment["decoder"])
    else:
        text, audit = generator.generate_body(messages, cap)
    record = {key: request[key] for key in PREDICTION_FIELDS}
    record.update(generated_text=text, generation_metadata=audit)
    try:
        if audit["generated_tokens"] > cap:
            raise ValueError("Generation exceeded cap; no truncation permitted")
        if "<think>" in audit["raw_generated_text"] or "</think>" in audit["raw_generated_text"]:
            raise ValueError("Generated thinking tokens")
        actual = check_completion(tokenizer, text, request["budget_tokens"], [], request["request_id"])
        sections, diagnostics = direct.parse_sections(text, direct.required_topics(request, article))
    except ValueError as error:
        error.generated_record = record
        raise
    record.update(generated_text=text, topic_sections=sections, parser_diagnostics=diagnostics,
                  generation_metadata={**audit, "method": experiment["method"],
                                       "run_fingerprint": fingerprint, "generation_calls": 1,
                                       "generation_cap": cap, "actual_output_tokens": actual,
                                       "request_seconds": perf_counter() - started})
    validate_inputs([record], [])
    return record


def run_identity(config, split, data_root, requests, output, experiment):
    identity, _ = direct.run_identity(config, split, data_root, requests, output)
    identity.update(method=experiment["method"], experiment=experiment,
                    prompt_version=experiment["id"],
                    prompt_sha256=digest((experiment["system_prompt"] + "\n" + experiment["user_template"]).encode()),
                    research_code_sha256={name: digest((PROJECT_ROOT / name).read_bytes()) for name in
                                          ("scripts/iterative_strong.py", "strong-baseline.py")})
    if experiment.get("decoder"):
        identity["research_code_sha256"]["selected_decoder"] = digest(
            Path(decoder_module(experiment).__file__).read_bytes())
        identity["research_code_sha256"]["scripts/constrained_decoding.py"] = digest(
            (PROJECT_ROOT / "scripts/constrained_decoding.py").read_bytes())
        identity["sentence_early_stopping"] = True
    return identity, digest(json.dumps(identity, sort_keys=True).encode())


def validate_records(records, requests, articles, tokenizer, experiment, fingerprint):
    if records:
        validate_inputs(records, [])
    if [r["request_id"] for r in records] != [r["request_id"] for r in requests[:len(records)]]:
        raise ValueError("Resume requires exact request-order prefix")
    for record, request in zip(records, requests, strict=False):
        if any(record[k] != request[k] for k in PREDICTION_FIELDS):
            raise ValueError("Saved request metadata mismatch")
        text, audit = record["generated_text"], record["generation_metadata"]
        ids = audit["generated_token_ids"]
        prompt = tokenizer.apply_chat_template(build_messages(request, articles[request["doc_id"]], experiment),
                                                tokenize=False, add_generation_prompt=True, enable_thinking=False)
        cap = direct.generation_cap(request["budget_tokens"])
        actual = check_completion(tokenizer, text, request["budget_tokens"], [], request["request_id"])
        expected = dict(prompt_sha256=digest(prompt.encode()), input_tokens=count_tokens(tokenizer, prompt),
                        generation_calls=1, run_fingerprint=fingerprint, method=experiment["method"],
                        generated_tokens=len(ids), actual_output_tokens=actual, generation_cap=cap,
                        cap_hit=len(ids) >= cap,
                        raw_generated_text=tokenizer.decode(ids, skip_special_tokens=False),
                        decoded_body_before_strip=tokenizer.decode(ids, skip_special_tokens=True))
        if any(audit.get(k) != v for k, v in expected.items()) or len(ids) > cap:
            raise ValueError("Saved token/prompt/provenance audit mismatch")
        if text != tokenizer.decode(ids, skip_special_tokens=True).strip():
            raise ValueError("Saved text differs from raw generated tokens")
        if "<think>" in audit["raw_generated_text"] or "</think>" in audit["raw_generated_text"]:
            raise ValueError("Generated thinking content")
        sections, diagnostics = direct.parse_sections(text, direct.required_topics(request, articles[request["doc_id"]]))
        if record["topic_sections"] != sections or record["parser_diagnostics"] != diagnostics:
            raise ValueError("Saved literal parsing mismatch")
        if experiment.get("decoder"):
            SectionConstraint = decoder_module(experiment).SectionConstraint
            forced = audit["forced_tokens"]
            if any(ids[s["offset"]] != s["token_id"] for s in forced):
                raise ValueError("Saved forced token trace differs from actual stream")
            replay = SectionConstraint(tokenizer, direct.required_topics(request, articles[request["doc_id"]]),
                                       request["focus_topic_id"], request["budget_tokens"], cap, 0, tokenizer.eos_token_id,
                                       experiment["decoder"]["focus_sentences"],
                                       experiment["decoder"].get("background_period_margin"),
                                       experiment["decoder"].get("focus_period_margin"))
            period_events = {e["offset"]: e for e in audit["constraint_events"] if e["reason"] == "model_supported_period"}
            decimal_events = {e["offset"]: e for e in audit["constraint_events"] if e["reason"] == "decimal_continuation"}
            for offset, actual_id in enumerate(ids):
                continuation = decimal_events.get(offset, {}).get("continuation", tokenizer.decode([actual_id], skip_special_tokens=False))
                expected_id = replay.forced_token(ids[:offset], continuation=continuation)
                if expected_id is None and offset in period_events:
                    event = period_events[offset]
                    if not replay.record_supported_period(ids[:offset], event["best_legal_logit"], event["period_logit"]):
                        raise ValueError("Saved early-period intervention violates policy")
                    expected_id = replay.period[0]
                if expected_id is not None and expected_id != actual_id:
                    raise ValueError("Saved stream violates deterministic constraint replay")
            if replay.steps != forced or replay.events != audit["constraint_events"]:
                raise ValueError("Saved constraint trace differs from deterministic replay")
            if not diagnostics["structure_ok"] or diagnostics["empty_body_topic_ids"]:
                raise ValueError("Constrained generation failed complete nonempty structure")


def run_generation(output, requests, articles, tokenizer, config, experiment, identity, fingerprint, resume=False):
    from scripts.smoke_test_qwen3 import environment_info

    scaling_root = PROJECT_ROOT / "outputs/model_scale"
    if not (output.resolve().is_relative_to(RESEARCH_ROOT)
            or output.resolve().is_relative_to(scaling_root)):
        raise ValueError("Research outputs must be in iterative_research; historical files are protected")
    output.parent.mkdir(parents=True, exist_ok=True)
    meta_path = output.with_suffix(output.suffix + ".meta.json")
    with output.with_suffix(output.suffix + ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if not resume and (output.exists() or meta_path.exists()):
            raise ValueError("Output exists; choose a new experiment or exact --resume")
        if resume:
            metadata = json.loads(meta_path.read_text())
            if metadata["identity"] != identity or metadata["run_fingerprint"] != fingerprint:
                raise ValueError("Resume provenance mismatch")
            records = read_jsonl(output) if output.exists() else []
            validate_records(records, requests, articles, tokenizer, experiment, fingerprint)
        else:
            records = []
            metadata = dict(identity=identity, run_fingerprint=fingerprint, created_at_utc=utc_now(), attempts=[])
        if len(records) == len(requests):
            print(f"Already complete: {len(records)} requests; no model loaded")
            return
        attempt = dict(started_at_utc=utc_now(), environment=environment_info(), resumed_requests=len(records))
        metadata["attempts"].append(attempt)
        metadata.update(status="running", completed_requests=len(records))
        write_metadata(meta_path, metadata)
        generator = None
        try:
            local, decoding = check_model_config(config)
            if experiment.get("decoder"):
                ConstrainedGenerator = decoder_module(experiment).ConstrainedGenerator
                generator = ConstrainedGenerator(local, tokenizer, decoding, require_bf16=config.get("model_id") == "Qwen/Qwen3-4B")
            else:
                generator = Generator(local, tokenizer, decoding, require_bf16=config.get("model_id") == "Qwen/Qwen3-4B")
            attempt.update(dtype=generator.dtype, device=str(generator.device), decoding=decoding)
            for request in requests[len(records):]:
                record = generate_request(request, articles[request["doc_id"]], tokenizer, generator, experiment, fingerprint)
                records.append(record)
                atomic_write(output, "".join(json.dumps(r, ensure_ascii=False, allow_nan=False) + "\n" for r in records))
                metadata["completed_requests"] = len(records)
                write_metadata(meta_path, metadata)
                print(f"{len(records)}/{len(requests)} {request['request_id']} "
                      f"tokens={record['generation_metadata']['actual_output_tokens']} "
                      f"sections={len(record['topic_sections'])}/{len(request['required_topic_ids'])}", flush=True)
            validate_records(records, requests, articles, tokenizer, experiment, fingerprint)
            metadata["status"] = "complete"
        except BaseException as error:
            metadata["status"] = "failed"
            attempt["error"] = f"{type(error).__name__}: {error}"
            if hasattr(error, "generated_record"):
                failed_path = output.with_suffix(f".failed-attempt-{len(metadata['attempts']):03d}.json")
                if failed_path.exists():
                    raise RuntimeError("Refusing to overwrite a failed raw generation") from error
                write_metadata(failed_path, dict(status="invalid", error=attempt["error"],
                                                run_fingerprint=fingerprint, record=error.generated_record))
                attempt["failed_raw_generation"] = str(failed_path)
            raise
        finally:
            if hasattr(generator, "runtime_metrics"):
                attempt["runtime"] = generator.runtime_metrics()
            attempt["finished_at_utc"] = utc_now()
            write_metadata(meta_path, metadata)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-config", type=Path, default=PROJECT_ROOT / "configs/model.yaml")
    parser.add_argument("--split", choices=("dev",), required=True, help="Test disabled until a Dev method is frozen")
    parser.add_argument("--experiment", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-pairs", type=int)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    experiment = json.loads(args.experiment.read_text())
    config = yaml.safe_load(args.model_config.read_text())
    local, _ = check_model_config(config)
    data_root = PROJECT_ROOT / "dataset/V1/M1_Data_Submission"
    articles, requests = load_inputs(data_root, args.split)
    requests = select_experiment_requests(requests, experiment, args.max_pairs)
    tokenizer, _ = load_output_tokenizer(local, config)
    identity, fingerprint = run_identity(config, args.split, data_root, requests, args.output, experiment)
    if args.dry_run:
        print(json.dumps({"identity": identity, "run_fingerprint": fingerprint,
                          "prompts": {r["request_id"]: build_messages(r, articles[r["doc_id"]], experiment)
                                      for r in requests}}, indent=2, ensure_ascii=False))
        return
    run_generation(args.output, requests, articles, tokenizer, config, experiment, identity, fingerprint, args.resume)


if __name__ == "__main__":
    main()
