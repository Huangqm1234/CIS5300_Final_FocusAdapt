import argparse
from collections import Counter, defaultdict
from contextlib import redirect_stdout
from copy import deepcopy
from datetime import datetime, timezone
from itertools import islice
import json
import math
from pathlib import Path
import re
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
TOKEN_GAIN = "focus_swap_token_share_gain"
FACT_GAIN = "focus_swap_fact_coverage_gain"
ESSENTIAL_GAIN = "focus_swap_essential_fact_gain"


def unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key {key!r}")
        result[key] = value
    return result


def read_jsonl(path):
    records = []
    with Path(path).open(encoding="utf-8") as source:
        for line_number, line in enumerate(source, 1):
            if not line.strip():
                continue
            try:
                record = json.loads(line, object_pairs_hook=unique_object)
                if not isinstance(record, dict):
                    raise ValueError("expected a JSON object")
            except ValueError as error:
                raise ValueError(f"{path}:{line_number}: {error}") from error
            records.append(record)
    return records


def require_text(record, fields, context):
    for field in fields:
        if not isinstance(record.get(field), str) or not record[field].strip():
            raise ValueError(f"{context}: {field} must be a non-empty string")


def validate_inputs(predictions, facts):
    if not predictions:
        raise ValueError("predictions must contain at least one request")
    request_ids, fact_ids, topic_docs, pairs = set(), set(), {}, {}

    def register_topic(topic, doc):
        if topic in topic_docs and topic_docs[topic] != doc:
            raise ValueError(f"topic {topic!r} belongs to inconsistent doc_id values")
        topic_docs[topic] = doc

    for index, record in enumerate(predictions, 1):
        context = f"prediction {index} ({record.get('request_id', '?')})"
        require_text(record, ("request_id", "pair_id", "doc_id", "focus_topic_id"), context)
        if record["request_id"] in request_ids:
            raise ValueError(f"{context}: duplicate request_id")
        request_ids.add(record["request_id"])
        topics = record.get("required_topic_ids")
        if (not isinstance(topics, list) or not topics
                or any(not isinstance(t, str) or not t.strip() for t in topics)
                or len(topics) != len(set(topics))):
            raise ValueError(f"{context}: required_topic_ids must be a non-empty list of unique strings")
        if record["focus_topic_id"] not in topics:
            raise ValueError(f"{context}: focus_topic_id must be in required_topic_ids")
        budget = record.get("budget_tokens")
        if type(budget) is not int or budget <= 0:
            raise ValueError(f"{context}: budget_tokens must be a positive integer")
        if not isinstance(record.get("generated_text"), str):
            raise ValueError(f"{context}: generated_text must be a string (empty is allowed)")
        sections = record.get("topic_sections")
        if not isinstance(sections, dict) or any(not isinstance(s, str) for s in sections.values()):
            raise ValueError(f"{context}: topic_sections must map topic IDs to strings")
        if set(sections) - set(topics):
            raise ValueError(f"{context}: topic_sections has topics outside required_topic_ids")

        spans = []
        for topic, section in sections.items():
            if not section:
                continue
            start = record["generated_text"].find(section)
            while start >= 0 and any(start < end and start + len(section) > begin for begin, end in spans):
                start = record["generated_text"].find(section, start + 1)
            if start < 0:
                raise ValueError(f"{context}: section {topic!r} must occur verbatim without overlap in generated_text")
            spans.append((start, start + len(section)))
        signature = (record["doc_id"], tuple(topics), budget)
        if record["pair_id"] in pairs and pairs[record["pair_id"]] != signature:
            raise ValueError(f"{context}: inconsistent doc/topics/budget within pair_id")
        pairs[record["pair_id"]] = signature
        for topic in topics:
            register_topic(topic, record["doc_id"])

    for index, fact in enumerate(facts, 1):
        context = f"fact {index} ({fact.get('fact_id', '?')})"
        require_text(fact, ("fact_id", "doc_id", "topic_id", "claim", "verification_status",
                            "essentiality_status"), context)
        if fact["fact_id"] in fact_ids:
            raise ValueError(f"{context}: duplicate fact_id")
        fact_ids.add(fact["fact_id"])
        if type(fact.get("is_essential")) is not bool:
            raise ValueError(f"{context}: is_essential must be a boolean")
        if (fact["verification_status"] == "verified_by_team"
                and fact["essentiality_status"] != "reviewed_by_team"):
            raise ValueError(f"{context}: verified facts require essentiality_status=reviewed_by_team")
        register_topic(fact["topic_id"], fact["doc_id"])


def split_units(section):
    
    units = []
    lines = section.splitlines()
    for index, line in enumerate(lines):
        line = line.strip()
        if (not line or re.match(r"^#{1,6}\s", line)
                or re.fullmatch(r"\*\*[^*]+\*\*:?", line)
                or re.fullmatch(r"[=-]{2,}", line)
                or (index + 1 < len(lines) and re.fullmatch(r"[=-]{2,}", lines[index + 1].strip()))):
            continue
        line = re.sub(r"^(?:[-*+•]|\d+[.)])\s+", "", line)
        units.extend(part.strip() for part in re.split(r"(?<=[.!?])\s+", line) if part.strip())
    return units


def label_indices(id2label):
    labels = {str(label).strip().lower(): int(index) for index, label in id2label.items()}
    if set(labels) != {"entailment", "contradiction", "neutral"} or set(labels.values()) != {0, 1, 2}:
        raise ValueError(f"NLI id2label must explicitly name entailment/contradiction/neutral: {id2label}")
    return labels


class NLIClassifier:
    def __init__(self, model_id, revision, device, batch_size, max_length, cache_dir, local_files_only=False):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        if not re.fullmatch(r"[0-9a-f]{40}", revision):
            raise ValueError("NLI revision must be an exact 40-character commit SHA")
        if batch_size < 1 or max_length < 1:
            raise ValueError("NLI batch_size and max_length must be positive")
        self.torch = torch
        self.batch_size = batch_size
        self.max_length = max_length
        chosen_device = "cuda" if torch.cuda.is_available() else "cpu"
        if device != "auto":
            chosen_device = device
        options = dict(revision=revision, cache_dir=cache_dir, trust_remote_code=False,
                       local_files_only=local_files_only, token=False)
        self.tokenizer = AutoTokenizer.from_pretrained(model_id, **options)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            model_id, dtype=torch.float32, **options
        ).to(chosen_device).eval()
        self.labels = label_indices(self.model.config.id2label)
        if max_length > self.model.config.max_position_embeddings:
            raise ValueError("NLI max_length exceeds the model's max_position_embeddings")
        self.device = next(self.model.parameters()).device
        self.pair_count = 0
        self.metadata = {
            "model_id": model_id, "revision": revision, "device": str(self.device),
            "id2label": self.model.config.id2label, "batch_size": batch_size,
            "max_length": max_length, "dtype": str(next(self.model.parameters()).dtype),
            "trust_remote_code": False, "local_files_only": local_files_only,
        }

    def predict(self, pairs):
        
        iterator = iter(pairs)
        while batch := list(islice(iterator, self.batch_size)):
            inputs = self.tokenizer(
                [premise for premise, _ in batch], [claim for _, claim in batch],
                padding=True, truncation=False, return_tensors="pt",
            )
            if inputs["input_ids"].shape[1] > self.max_length:
                raise ValueError(f"NLI pair exceeds max_length={self.max_length}; no text was silently truncated")
            inputs = inputs.to(self.device)
            with self.torch.inference_mode():
                probabilities = self.model(**inputs).logits.softmax(dim=-1).cpu().tolist()
            self.pair_count += len(batch)
            for row in probabilities:
                yield row[self.labels["entailment"]], row[self.labels["contradiction"]]


def fact_status(entailment, contradiction, threshold):
    if entailment >= threshold and entailment > contradiction:
        return "covered"
    if contradiction >= threshold and contradiction >= entailment:
        return "contradicted"
    return "uncovered"


def mean(values):
    eligible = [value for value in values if value is not None]
    return sum(eligible) / len(eligible) if eligible else None


def coverage(decisions):
    return sum(d["status"] == "covered" for d in decisions) / len(decisions) if decisions else None


def compute_focus_swap_metrics(request_rows):
    
    groups = defaultdict(list)
    for row in request_rows:
        groups[row["pair_id"]].append(row)
    pairs, warnings = [], []
    for pair_id, members in sorted(groups.items()):

        members = sorted(members, key=lambda row: (row["focus_topic_id"], row["request_id"]))
        budgets = sorted({row["budget_tokens"] for row in members})
        pair = {
            "pair_id": pair_id, "request_ids": [row["request_id"] for row in members],
            "budget_tokens": budgets[0] if len(budgets) == 1 else None,
            "observed_budget_tokens": budgets,
            TOKEN_GAIN: None, FACT_GAIN: None,
            "token_share_terms": None, "fact_coverage_terms": None, "skipped_reasons": {},
        }
        reason = None
        if len(members) != 2:
            reason = "incomplete_pair" if len(members) == 1 else "more_than_two_records"
        else:
            a, b = members
            for key in ("doc_id", "budget_tokens", "required_topic_ids"):
                if a[key] != b[key]:
                    reason = f"mismatched_{key}"
                    break
            if reason is None and a["focus_topic_id"] == b["focus_topic_id"]:
                reason = "same_focus_topic"
        if reason:
            pair["skipped_reasons"] = {TOKEN_GAIN: reason, FACT_GAIN: reason}
        else:
            topic_a, topic_b = a["focus_topic_id"], b["focus_topic_id"]
            pair.update(doc_id=a["doc_id"], required_topic_ids=a["required_topic_ids"],
                        topic_a=topic_a, topic_b=topic_b,
                        request_a=a["request_id"], request_b=b["request_id"])
            for metric, field, terms_key, undefined_reason in (
                (TOKEN_GAIN, "topic_token_shares", "token_share_terms", "no_section_tokens"),
                (FACT_GAIN, "per_topic_fact_coverage", "fact_coverage_terms", "no_verified_focus_facts"),
            ):
                terms = {"a_in_a": a[field][topic_a], "a_in_b": b[field][topic_a],
                         "b_in_a": a[field][topic_b], "b_in_b": b[field][topic_b]}
                pair[terms_key] = terms
                if any(value is None for value in terms.values()):
                    pair["skipped_reasons"][metric] = undefined_reason
                else:
                    pair[metric] = ((terms["a_in_a"] - terms["a_in_b"])
                                    + (terms["b_in_b"] - terms["b_in_a"])) / 2
        for metric, reason in pair["skipped_reasons"].items():
            warnings.append(f"{pair_id}: {metric} skipped: {reason}")
        pairs.append(pair)

    def summarize(records):
        return {
            TOKEN_GAIN: mean(pair[TOKEN_GAIN] for pair in records),
            FACT_GAIN: mean(pair[FACT_GAIN] for pair in records),
            "pair_group_count": len(records),
            "eligible_pair_counts": {metric: sum(pair[metric] is not None for pair in records)
                                     for metric in (TOKEN_GAIN, FACT_GAIN)},
            "pairs_skipped": {
                metric: dict(Counter(pair["skipped_reasons"][metric] for pair in records
                                     if metric in pair["skipped_reasons"]))
                for metric in (TOKEN_GAIN, FACT_GAIN)
            },
        }

    metrics = summarize(pairs)
    budgets = sorted({pair["budget_tokens"] for pair in pairs if pair["budget_tokens"] is not None})
    metrics["focus_swap_by_budget"] = {
        str(budget): summarize([pair for pair in pairs if pair["budget_tokens"] == budget])
        for budget in budgets
    }

    metrics["pairs_without_budget_stratum"] = sum(pair["budget_tokens"] is None for pair in pairs)
    return {"metrics": metrics, "pairs": pairs, "warnings": warnings}


def add_essential_metrics(result):
    
    result = deepcopy(result)
    rows, metrics = result["requests"], result["metrics"]
    essential_by_request = {}
    for row in rows:
        by_topic = {
            topic: [d for d in row["fact_decisions"]
                    if d["topic_id"] == topic and d["is_essential"] is True]
            for topic in row["required_topic_ids"]
        }
        essential_by_request[row["request_id"]] = by_topic
        row["per_topic_essential_fact_coverage"] = {
            topic: coverage(decisions) for topic, decisions in by_topic.items()
        }
        focus = by_topic[row["focus_topic_id"]]
        row["focus_essential_coverage"] = coverage(focus)
        row["focus_essential_fact_count"] = len(focus)
    focus_mean = mean(row["focus_essential_coverage"] for row in rows)
    background_mean = metrics["essential_coverage"]
    defined = focus_mean is not None and background_mean is not None
    fas = (2 * focus_mean * background_mean / (focus_mean + background_mean)
           if defined and focus_mean + background_mean > 0 else 0.0)
    metrics.update(focus_essential_coverage=focus_mean, essential_fas=fas,
                   essential_fas_percent=100 * fas, essential_fas_defined=defined)
    metrics["eligible_requests"]["focus_essential_coverage"] = sum(
        row["focus_essential_coverage"] is not None for row in rows)
    if not defined:
        result["warnings"].append(
            "Essential-FAS has an ineligible component (no non-empty denominators); "
            "numeric fallback is 0, essential_fas_defined=false")

    for pair in result["pairs"]:
        pair[ESSENTIAL_GAIN] = None
        pair["essential_fact_coverage_terms"] = None

        reason = None
        if "request_a" not in pair:
            reason = pair["skipped_reasons"][FACT_GAIN]
        else:
            a = essential_by_request[pair["request_a"]]
            b = essential_by_request[pair["request_b"]]
            topic_a, topic_b = pair["topic_a"], pair["topic_b"]
            for topic in (topic_a, topic_b):
                if {d["fact_id"] for d in a[topic]} != {d["fact_id"] for d in b[topic]}:
                    raise ValueError(f"{pair['pair_id']}: inconsistent verified essential facts for {topic}")
            terms = {"a_in_a": coverage(a[topic_a]), "a_in_b": coverage(b[topic_a]),
                     "b_in_a": coverage(a[topic_b]), "b_in_b": coverage(b[topic_b])}
            pair["essential_fact_coverage_terms"] = terms
            if any(value is None for value in terms.values()):
                reason = "no_verified_essential_focus_facts"
            else:
                pair[ESSENTIAL_GAIN] = ((terms["a_in_a"] - terms["a_in_b"])
                                        + (terms["b_in_b"] - terms["b_in_a"])) / 2
        pair["essential_skipped_reason"] = reason
        if reason:
            result["warnings"].append(f"{pair['pair_id']}: {ESSENTIAL_GAIN} skipped: {reason}")

    def summarize(pairs):
        return {
            ESSENTIAL_GAIN: mean(pair[ESSENTIAL_GAIN] for pair in pairs),
            "essential_eligible_pair_count": sum(pair[ESSENTIAL_GAIN] is not None for pair in pairs),
            "essential_pairs_skipped": dict(Counter(pair["essential_skipped_reason"] for pair in pairs
                                                    if pair["essential_skipped_reason"])),
        }

    metrics.update(summarize(result["pairs"]))
    for budget, group in metrics["focus_swap_by_budget"].items():
        group.update(summarize([pair for pair in result["pairs"] if pair["budget_tokens"] == int(budget)]))
    return result


def evaluate(predictions, facts, tokenizer, classifier, threshold=0.5):
    
    if not math.isfinite(threshold) or not 0 <= threshold <= 1:
        raise ValueError("threshold must be finite and between 0 and 1")
    validate_inputs(predictions, facts)
    verified = [f for f in facts if f["verification_status"] == "verified_by_team"]
    by_topic = defaultdict(list)
    for fact in verified:
        by_topic[(fact["doc_id"], fact["topic_id"])].append(fact)
    used_fact_ids, rows, warnings = set(), [], []
    counts = Counter(covered=0, contradicted=0, uncovered=0)
    topic_shares = defaultdict(list)

    def tokens(text):
        return len(tokenizer.encode(text, add_special_tokens=False))

    for prediction in predictions:
        topics = prediction["required_topic_ids"]
        sections = prediction["topic_sections"]
        missing = [topic for topic in topics if topic not in sections]
        empty = [topic for topic in topics if topic in sections and not sections[topic].strip()]
        units = {topic: split_units(sections.get(topic, "")) for topic in topics}
        selected = [fact for topic in topics for fact in by_topic[(prediction["doc_id"], topic)]]
        unannotated = [topic for topic in topics if not by_topic[(prediction["doc_id"], topic)]]
        for description, values in (("missing topic sections", missing), ("empty topic sections", empty),
                                    ("topics without verified facts", unannotated)):
            if values:
                warnings.append(f"{prediction['request_id']}: {description}: {', '.join(values)}")
        decisions = [{
            "fact_id": fact["fact_id"], "topic_id": fact["topic_id"], "claim": fact["claim"],
            "is_essential": fact["is_essential"], "max_entailment": 0.0, "max_contradiction": 0.0,
            "entailment_premise": None, "contradiction_premise": None,
        } for fact in selected]
        indexed_pairs = [(index, premise, fact["claim"]) for index, fact in enumerate(selected)
                         for premise in units[fact["topic_id"]]]
        scores = classifier.predict((premise, claim) for _, premise, claim in indexed_pairs)
        for (index, premise, _), (entailment, contradiction) in zip(indexed_pairs, scores, strict=True):
            decision = decisions[index]
            if entailment > decision["max_entailment"]:
                decision["max_entailment"] = entailment
                decision["entailment_premise"] = premise
            if contradiction > decision["max_contradiction"]:
                decision["max_contradiction"] = contradiction
                decision["contradiction_premise"] = premise
        for decision in decisions:

            decision["status"] = (fact_status(decision["max_entailment"], decision["max_contradiction"], threshold)
                                  if units[decision["topic_id"]] else "uncovered")
            counts[decision["status"]] += 1
            used_fact_ids.add(decision["fact_id"])
        focus = [d for d in decisions if d["topic_id"] == prediction["focus_topic_id"]]
        essential = [d for d in decisions if d["topic_id"] != prediction["focus_topic_id"] and d["is_essential"]]
        section_counts = {topic: tokens(sections[topic]) if sections.get(topic, "").strip() else 0
                          for topic in topics}
        section_total = sum(section_counts.values())
        shares = {topic: count / section_total if section_total else None for topic, count in section_counts.items()}
        for topic, share in shares.items():
            topic_shares[topic].append(share)
        output_tokens = tokens(prediction["generated_text"])
        rows.append({
            "request_id": prediction["request_id"], "pair_id": prediction["pair_id"],
            "doc_id": prediction["doc_id"], "focus_topic_id": prediction["focus_topic_id"],
            "required_topic_ids": topics,
            "focus_coverage": coverage(focus), "essential_coverage": coverage(essential),
            "overall_coverage": coverage(decisions),
            "per_topic_fact_coverage": {topic: coverage([d for d in decisions if d["topic_id"] == topic])
                                        for topic in topics},
            "focus_fact_count": len(focus), "essential_fact_count": len(essential),
            "verified_fact_count": len(decisions), "fact_decisions": decisions,
            "missing_topic_sections": missing, "empty_topic_sections": empty,
            "topics_without_verified_facts": unannotated, "nli_pair_count": len(indexed_pairs),
            "output_tokens": output_tokens, "budget_tokens": prediction["budget_tokens"],
            "budget_utilization": output_tokens / prediction["budget_tokens"],
            "budget_violated": output_tokens > prediction["budget_tokens"],
            "section_token_counts": section_counts, "section_token_total": section_total,
            "topic_token_shares": shares, "focus_token_share": shares[prediction["focus_topic_id"]],
        })
    focus_mean = mean(row["focus_coverage"] for row in rows)
    essential_mean = mean(row["essential_coverage"] for row in rows)
    defined = focus_mean is not None and essential_mean is not None
    fas = (2 * focus_mean * essential_mean / (focus_mean + essential_mean)
           if defined and focus_mean + essential_mean > 0 else 0.0)
    if not defined:
        warnings.append("FAS has an ineligible component (no non-empty denominators); numeric fallback is 0, fas_defined=false")
    metrics = {
        "fas": fas, "fas_percent": 100 * fas, "fas_defined": defined,
        "focus_coverage": focus_mean, "essential_coverage": essential_mean,
        "overall_coverage": mean(row["overall_coverage"] for row in rows),
        "focus_token_share": mean(row["focus_token_share"] for row in rows),
        "per_topic_token_shares": {topic: mean(shares) for topic, shares in topic_shares.items()},
        "mean_output_tokens": mean(row["output_tokens"] for row in rows),
        "mean_budget_utilization": mean(row["budget_utilization"] for row in rows),
        "budget_violation_rate": mean(row["budget_violated"] for row in rows),
        "evaluated_requests": len(rows), "unique_verified_facts": len(used_fact_ids),
        "request_fact_evaluations": sum(counts.values()), "fact_status_counts": dict(counts),
        "nli_pair_count": sum(row["nli_pair_count"] for row in rows),
        "eligible_requests": {key: sum(row[key] is not None for row in rows)
                              for key in ("focus_coverage", "essential_coverage", "overall_coverage", "focus_token_share")},
        "requests_with_missing_sections": sum(bool(row["missing_topic_sections"]) for row in rows),
    }
    annotations = {
        "loaded": len(facts), "verified": len(verified), "included": len(used_fact_ids),
        "skipped": len(facts) - len(used_fact_ids),
        "skipped_unverified": len(facts) - len(verified),
        "skipped_outside_predictions": len(verified) - len(used_fact_ids),
    }
    swap = compute_focus_swap_metrics(rows)
    metrics.update(swap["metrics"])
    warnings.extend(swap["warnings"])
    return add_essential_metrics({"metrics": metrics, "annotations": annotations, "warnings": warnings,
                                  "requests": rows, "pairs": swap["pairs"]})


def load_output_tokenizer(path, config):
    from transformers import AutoTokenizer

    path = Path(path).expanduser().resolve()
    metadata_path = path / "model_metadata.json"
    metadata = json.loads(metadata_path.read_text()) if metadata_path.exists() else {}
    default_path = (PROJECT_ROOT / config["local_dir"]).resolve()
    if path == default_path and (metadata.get("repo_id") != config["model_id"]
                                 or metadata.get("revision") != config["revision"]):
        raise ValueError("Default Qwen tokenizer metadata does not match configs/model_qwen3_4b.yaml")
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True, trust_remote_code=False)
    return tokenizer, {
        "path": str(path), "model_id": metadata.get("repo_id"), "revision": metadata.get("revision"),
        "configured_model_id": config["model_id"], "configured_revision": config["revision"],
        "add_special_tokens": False, "headings_included": True,
    }


def print_report(result):
    metrics = result["metrics"]
    print(f"FocusAdapt Score: {metrics['fas']:.4f}")
    print(f"FAS percentage: {metrics['fas_percent']:.2f}% (defined: {metrics['fas_defined']})")
    for key in ("focus_coverage", "essential_coverage", "overall_coverage", "focus_token_share",
                "mean_output_tokens", "mean_budget_utilization", "budget_violation_rate"):
        value = metrics[key]
        print(f"{key}: {value:.6f}" if value is not None else f"{key}: N/A (no eligible requests)")
    for key in (TOKEN_GAIN, FACT_GAIN):
        value = metrics[key]
        print(f"{key}: {value:.6f}" if value is not None else f"{key}: N/A (no eligible pairs)")
    print(f"eligible_pair_counts: {json.dumps(metrics['eligible_pair_counts'], sort_keys=True)}")
    print(f"pairs_skipped: {json.dumps(metrics['pairs_skipped'], sort_keys=True)}")
    for budget, group in metrics["focus_swap_by_budget"].items():
        values = []
        for key in (TOKEN_GAIN, FACT_GAIN):
            value = f"{group[key]:.6f}" if group[key] is not None else "N/A"
            values.append(f"{key}={value} (n={group['eligible_pair_counts'][key]})")
        print(f"focus_swap_by_budget[{budget}]: {', '.join(values)}")
    for key in ("evaluated_requests", "unique_verified_facts", "request_fact_evaluations", "nli_pair_count",
                "eligible_requests", "fact_status_counts", "per_topic_token_shares"):
        print(f"{key}: {json.dumps(metrics[key], sort_keys=True)}")
    print(f"annotations: {json.dumps(result['annotations'], sort_keys=True)}")
    print(f"NLI device: {result['run']['nli']['device']}")
    for key in ("focus_essential_coverage", ESSENTIAL_GAIN, "essential_fas"):
        value = metrics[key]
        print(f"{key}: {value:.6f}" if value is not None else f"{key}: N/A (no eligible denominators)")
    print(f"essential_fas_defined: {metrics['essential_fas_defined']}")
    print(f"essential_eligible_pair_count: {metrics['essential_eligible_pair_count']}")
    print(f"essential_pairs_skipped: {json.dumps(metrics['essential_pairs_skipped'], sort_keys=True)}")
    for budget, group in metrics["focus_swap_by_budget"].items():
        value = f"{group[ESSENTIAL_GAIN]:.6f}" if group[ESSENTIAL_GAIN] is not None else "N/A"
        print(f"focus_swap_by_budget[{budget}]: {ESSENTIAL_GAIN}={value} "
              f"(n={group['essential_eligible_pair_count']})")
    for warning in result["warnings"]:
        print(f"WARNING: {warning}")


def main():
    import yaml

    config = yaml.safe_load((PROJECT_ROOT / "configs/scoring.yaml").read_text())
    model_config = yaml.safe_load((PROJECT_ROOT / "configs/model_qwen3_4b.yaml").read_text())
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-config", type=Path, help="Validate explicit generator/tokenizer provenance")
    parser.add_argument("--predictions", required=True, type=Path)
    parser.add_argument("--gold-facts", required=True, type=Path)
    parser.add_argument("--output-json", type=Path)
    parser.add_argument("--tokenizer-path", type=Path, default=PROJECT_ROOT / model_config["local_dir"])
    parser.add_argument("--nli-model", default=config["model_id"])
    parser.add_argument("--nli-revision", help="Exact commit SHA; required when overriding --nli-model.")
    parser.add_argument("--device", default=config["device"], help="auto (CUDA if available), cpu, cuda, or cuda:N")
    parser.add_argument("--threshold", type=float, default=config["threshold"])
    parser.add_argument("--batch-size", type=int, default=config["batch_size"])
    parser.add_argument("--max-length", type=int, default=config["max_length"], help="Reject longer NLI pairs; never truncate silently.")
    parser.add_argument("--cache-dir", type=Path, default=PROJECT_ROOT / config["cache_dir"])
    parser.add_argument("--local-files-only", action="store_true", help="Use only cached NLI files; Qwen tokenizer is always local.")
    args = parser.parse_args()
    try:
        input_identity = None
        if args.model_config:
            from scripts.simple_baseline import check_model_config, digest
            model_config = yaml.safe_load(args.model_config.read_text())
            local, _ = check_model_config(model_config)
            if args.tokenizer_path.resolve() != local:
                raise ValueError("Scoring tokenizer path differs from the selected model config")
            metadata = json.loads(args.predictions.with_suffix(args.predictions.suffix + ".meta.json").read_text())
            input_identity = metadata["identity"]
            if (metadata.get("status") != "complete"
                    or input_identity["model_id"] != model_config["model_id"]
                    or input_identity["model_revision"] != model_config["revision"]
                    or input_identity["tokenizer_revision"] != model_config["revision"]
                    or any(input_identity["tokenizer_sha256"][name] != digest((local / name).read_bytes())
                           for name in ("tokenizer.json", "tokenizer_config.json"))):
                raise ValueError("Prediction provenance does not match the scoring tokenizer")
        revision = args.nli_revision or config["revision"]
        if args.nli_model != config["model_id"] and not args.nli_revision:
            raise ValueError("Overriding --nli-model requires --nli-revision")
        if not re.fullmatch(r"[0-9a-f]{40}", revision):
            raise ValueError("NLI revision must be an exact 40-character commit SHA")
        if not math.isfinite(args.threshold) or not 0 <= args.threshold <= 1:
            raise ValueError("threshold must be finite and between 0 and 1")
        if args.batch_size < 1 or args.max_length < 1:
            raise ValueError("batch-size and max-length must be positive")
        predictions, facts = read_jsonl(args.predictions), read_jsonl(args.gold_facts)
        validate_inputs(predictions, facts)

        with redirect_stdout(sys.stderr):
            tokenizer, tokenizer_metadata = load_output_tokenizer(args.tokenizer_path, model_config)
            classifier = NLIClassifier(args.nli_model, revision, args.device, args.batch_size,
                                       args.max_length, args.cache_dir, args.local_files_only)
            result = evaluate(predictions, facts, tokenizer, classifier, args.threshold)
        result["run"] = {
            "recorded_at_utc": datetime.now(timezone.utc).isoformat(),
            "predictions": str(args.predictions.resolve()), "gold_facts": str(args.gold_facts.resolve()),
            "threshold": args.threshold, "nli": classifier.metadata, "tokenizer": tokenizer_metadata,
        }
        if input_identity is not None:
            result["run"]["input_model_provenance"] = input_identity
        if args.output_json:
            if args.output_json.resolve() in {args.predictions.resolve(), args.gold_facts.resolve()}:
                raise ValueError("output-json must not overwrite either input file")
            args.output_json.parent.mkdir(parents=True, exist_ok=True)
            args.output_json.write_text(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
        print_report(result)
    except (ValueError, OSError, RuntimeError) as error:
        parser.exit(2, f"Scoring error: {error}\n")


if __name__ == "__main__":
    main()
