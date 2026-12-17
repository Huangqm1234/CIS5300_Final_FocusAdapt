from collections import defaultdict


PROVENANCE_KEYS = ("model_id", "model_revision", "model_config", "tokenizer_id",
                   "tokenizer_revision", "tokenizer_sha256", "input_sha256",
                   "implementation_sha256", "shared_code_sha256", "prompt_sha256",
                   "research_code_sha256")


def validate_pairs(rows):
    pairs = defaultdict(list)
    seen = set()
    for row in rows:
        if row["request_id"] in seen:
            raise ValueError("Duplicate request")
        seen.add(row["request_id"])
        pairs[row["pair_id"]].append(row)
        if row["generation_metadata"]["actual_output_tokens"] > row["budget_tokens"]:
            raise ValueError("Budget violation")
    if not pairs:
        raise ValueError("Missing pairs")
    for pair in pairs.values():
        if len(pair) != 2 or pair[0]["focus_topic_id"] == pair[1]["focus_topic_id"]:
            raise ValueError("Incomplete focus-swap pair")
        for key in ("doc_id", "budget_tokens", "required_topic_ids"):
            if pair[0][key] != pair[1][key]:
                raise ValueError("Invalid focus-swap pair")
        if any(r["focus_topic_id"] not in r["required_topic_ids"] for r in pair):
            raise ValueError("Unknown focus")
    return seen


def compare_runs(control, candidate, control_identity, candidate_identity,
                 control_runtime, candidate_runtime, *, changed_keys=(),
                 historical=False, paired_same_device=False):
    a, b = validate_pairs(control), validate_pairs(candidate)
    if a != b:
        raise ValueError("Mismatched request selections")
    for key in PROVENANCE_KEYS:
        if key not in control_identity or key not in candidate_identity:
            raise ValueError(f"Missing provenance: {key}")
        if key not in changed_keys and control_identity[key] != candidate_identity[key]:
            raise ValueError(f"Provenance mismatch: {key}")
    control_decoder = control_identity.get("experiment", {}).get("decoder")
    candidate_decoder = candidate_identity.get("experiment", {}).get("decoder")
    if control_decoder != candidate_decoder and "decoder" not in changed_keys:
        raise ValueError("Provenance mismatch: undeclared decoder configuration")
    same_device = control_runtime == candidate_runtime
    if not same_device and not (historical and paired_same_device):
        raise ValueError("A same-device paired control is required")
    original = {r["request_id"]: r for r in control}
    matches = {r["request_id"]: r["generation_metadata"]["generated_token_ids"] ==
               original[r["request_id"]]["generation_metadata"]["generated_token_ids"] for r in candidate}
    warnings = []
    if not same_device:
        warnings.append("Historical cross-device replay: not a causal control; token equality is nonfatal")
    elif not all(matches.values()) and not changed_keys:
        warnings.append("Within-device A/A token mismatch; investigate reproducibility before attributing effects")
    return dict(same_device=same_device, exact_matches=sum(matches.values()), requests=len(matches),
                token_matches=matches, warnings=warnings, historical=historical)
