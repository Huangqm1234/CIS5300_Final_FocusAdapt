import argparse
from collections import defaultdict
from contextlib import redirect_stdout
from itertools import islice
import json
import math
from pathlib import Path
import re
import sys

from .common import PROJECT_ROOT, digest, utc_now
from .glider import GliderJudge, RUBRICS, CRITERIA, RUBRIC_VERSION

REQUEST_METRICS = ("FEC", "BEC", "BU", "FR", "FF", "RD")
PAIR_METRICS = ("TG", "EG", "J-FG")
METRIC_ORDER = ("FEC", "BEC", "TG", "EG", "BU", "Comp.", "FR", "FF", "RD", "J-FG")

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
        sections = record.get("topic_sections", {})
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


def split_units(text, topics=()):
    
    labels = {topic['label'] for topic in topics}
    paragraphs, current = [], []
    lines = text.splitlines()
    for index, raw in enumerate(lines):
        line = raw.strip()
        heading = (re.match(r'^#{1,6}\s|^```|^~~~', line)
                   or re.fullmatch(r'\*\*[^*]+\*\*:?|__[^_]+__:?', line)
                   or re.fullmatch(r'[=-]{2,}', line) or line.rstrip(':') in labels
                   or (index + 1 < len(lines) and re.fullmatch(r'[=-]{2,}', lines[index + 1].strip())))
        bullet = re.match(r'^(?:[-*+•]|\d+[.)])\s+', line)
        if not line or heading or bullet:
            if current:
                paragraphs.append(' '.join(current))
                current = []
        if line and not heading:
            current.append(line[bullet.end():] if bullet else line)
    if current:
        paragraphs.append(' '.join(current))
    sentences = []
    for paragraph in paragraphs:

        protected = re.sub(r'\b(?:Mr|Mrs|Ms|Dr|Prof|Sr|Jr|St|vs|etc)\.|\b(?:[A-Za-z]\.){2,}',
                           lambda match: match.group().replace('.', '\ue000'), paragraph)
        sentences.extend(part.replace('\ue000', '.').strip() for part in
                         re.split(r'(?<=[.!?])\s+|(?<=[.!?]["”’])\s+', protected) if part.strip())
    return sentences


def mean(values):
    values = [value for value in values if value is not None]
    return sum(values) / len(values) if values else None


def essential_coverage(facts):
    essential = [fact['covered'] for fact in facts if fact['is_essential']]
    if not essential or any(value is None for value in essential):
        return None
    return 100 * sum(essential) / len(essential)


def fact_coverage(sentences, facts, classifier, threshold):
    
    results = [dict(fact_id=fact['fact_id'], topic_id=fact['topic_id'], claim=fact['claim'],
                    is_essential=fact['is_essential'], max_entailment=0.0,
                    best_sentence_index=None, covered=False) for fact in facts]
    pairs = [(index, sentence_index, sentence, fact['claim'])
             for index, fact in enumerate(facts) for sentence_index, sentence in enumerate(sentences)]
    error = None
    if pairs:
        try:
            scores = classifier.predict((sentence, claim) for _, _, sentence, claim in pairs)
            for (index, sentence_index, _, _), (entailment, _) in zip(pairs, scores, strict=True):
                if not math.isfinite(entailment) or not 0 <= entailment <= 1:
                    raise ValueError('Invalid NLI entailment probability')
                result = results[index]
                if entailment > result['max_entailment']:
                    result.update(max_entailment=entailment, best_sentence_index=sentence_index)
            for result in results:
                result['covered'] = result['max_entailment'] >= threshold
        except (ValueError, RuntimeError, OSError) as exception:
            error = str(exception)

            for result in results:
                result.update(max_entailment=None, best_sentence_index=None, covered=None)
    return results, error


def judge_score(judge, metric, data):
    try:
        result = judge.score(metric, data)
        if type(result.get('score')) is not int or not 1 <= result['score'] <= 5:
            result = dict(result, score=None, error=result.get('error') or 'Missing integer score from 1 to 5')
        return result
    except (ValueError, RuntimeError, OSError) as error:
        return dict(score=None, feedback='', highlights='', raw_output='', error=str(error))


def semantic_distribution(sentences, topics, tokenizer, judge):
    token_counts = [len(tokenizer.encode(sentence, add_special_tokens=False)) for sentence in sentences]
    ratings = [[judge_score(judge, 'topic', {'sentence': sentence,
                'candidate_topic': {'name': topic['label'], 'description': topic.get('description', ''),
                                    'source': topic['text']}}) for topic in topics] for sentence in sentences]
    matrix = [[rating['score'] for rating in row] for row in ratings]
    return topic_distribution(sentences, topics, token_counts, matrix, ratings)


def topic_distribution(sentences, topics, token_counts, matrix, ratings):
    weights, other_weights = [], []
    for row in matrix:
        if any(score is None for score in row):
            weights.append(None)
            other_weights.append(None)
        else:
            adjusted = [score - 1 for score in row]
            total = sum(adjusted)
            weights.append([score / total if total else 0.0 for score in adjusted])
            other_weights.append(0.0 if total else 1.0)
    total_tokens = sum(token_counts)
    valid = total_tokens > 0 and all(row is not None for row in weights)
    shares = {topic['topic_id']: (100 * sum(length * row[index] for length, row in zip(token_counts, weights))
                                 / total_tokens if valid else None) for index, topic in enumerate(topics)}
    other = 100 * sum(length * weight for length, weight in zip(token_counts, other_weights)) / total_tokens if valid else None
    return {'topic_ids': [topic['topic_id'] for topic in topics], 'sentences': sentences,
            'sentence_tokens': token_counts, 'relevance_matrix': matrix, 'weights': weights,
            'other_weights': other_weights, 'topic_shares': shares, 'other_share': other,
            'ratings': ratings, 'error': None if valid else (
                'No semantic tokens' if not total_tokens else 'Incomplete sentence-topic relevance matrix')}


def structural_completeness(text, topics):

    from .strong_baseline import parse_sections

    _, diagnostics = parse_sections(text, topics)
    passed = diagnostics['structure_ok'] and not diagnostics['empty_body_topic_ids']

    return bool(passed), diagnostics


def source_document(article):
    return {'title': article['title'], 'topics': [
        {'name': topic['label'], 'source': topic['text']} for topic in article['topics']]}


def focus_rating(judge, row, article, focus_id):
    ratings = row['judge']['focus_relevance']
    if focus_id not in ratings:
        topic = next(topic for topic in article['topics'] if topic['topic_id'] == focus_id)
        ratings[focus_id] = judge_score(judge, 'FR', {
            'original_document': source_document(article), 'summary': row['generated_text'],
            'focus_topic': {'name': topic['label'], 'source': topic['text']},
            'token_budget': row['budget_tokens'],
        })
    return ratings[focus_id]['score']


def swap_gain(aa, ba, bb, ab):
    if any(value is None for value in (aa, ba, bb, ab)):
        return None
    return 0.5 * (aa - ba + bb - ab)


def evaluate_pairs(rows, articles, judge):
    grouped = defaultdict(list)
    for row in rows:
        grouped[row['pair_id']].append(row)
    pairs = []
    for pair_id, members in sorted(grouped.items()):
        members = sorted(members, key=lambda row: (row['focus_topic_id'], row['request_id']))
        pair = {'pair_id': pair_id, 'request_ids': [row['request_id'] for row in members],
                'budget_tokens': members[0]['budget_tokens'], 'metrics': dict.fromkeys(PAIR_METRICS),
                'cross_focus_matrix': None, 'errors': {}}
        pairs.append(pair)
        if len(members) != 2 or members[0]['focus_topic_id'] == members[1]['focus_topic_id']:
            pair['errors']['pair'] = 'Expected two summaries with different focus topics'
            continue
        first, second = members
        focus_a, focus_b = first['focus_topic_id'], second['focus_topic_id']
        for metric, field in (('TG', 'topic_shares'), ('EG', 'essential_coverage_by_topic')):
            a = first['semantic'][field] if metric == 'TG' else first[field]
            b = second['semantic'][field] if metric == 'TG' else second[field]
            pair['metrics'][metric] = swap_gain(a[focus_a], b[focus_a], b[focus_b], a[focus_b])
            if pair['metrics'][metric] is None:
                pair['errors'][metric] = 'Missing topic shares or essential-fact denominators/scores'
        article = articles[first['doc_id']]
        matrix = [[focus_rating(judge, row, article, focus) for focus in (focus_a, focus_b)] for row in members]
        pair['cross_focus_matrix'] = {'request_ids': pair['request_ids'], 'focus_topic_ids': [focus_a, focus_b],
                                      'scores': matrix}
        pair['metrics']['J-FG'] = swap_gain(matrix[0][0], matrix[1][0], matrix[1][1], matrix[0][1])
        if pair['metrics']['J-FG'] is None:
            pair['errors']['J-FG'] = 'Missing cross-focus judge score'
    return pairs


def summarize(rows, pairs):
    metrics = {metric: mean(row['metrics'][metric] for row in rows) for metric in REQUEST_METRICS}
    metrics.update({metric: mean(pair['metrics'][metric] for pair in pairs) for metric in PAIR_METRICS})
    metrics['Comp.'] = {'passed': sum(row['metrics']['Comp.'] for row in rows), 'total': len(rows)}
    eligibility = {}
    for metric in REQUEST_METRICS + PAIR_METRICS:
        samples = rows if metric in REQUEST_METRICS else pairs
        valid = sum(sample['metrics'][metric] is not None for sample in samples)
        eligibility[metric] = {'valid': valid, 'missing': len(samples) - valid, 'total': len(samples)}
    return {'metrics': {metric: metrics[metric] for metric in METRIC_ORDER}, 'eligibility': eligibility}


def evaluate(predictions, facts, articles, tokenizer, classifier, judge, threshold=0.5):
    
    if not math.isfinite(threshold) or not 0 <= threshold <= 1:
        raise ValueError('threshold must be finite and between 0 and 1')
    validate_inputs(predictions, facts)
    article_map = {article['doc_id']: article for article in articles}
    if len(article_map) != len(articles):
        raise ValueError('Duplicate article doc_id')
    verified = [fact for fact in facts if fact['verification_status'] == 'verified_by_team']
    facts_by_topic = defaultdict(list)
    for fact in verified:
        facts_by_topic[(fact['doc_id'], fact['topic_id'])].append(fact)
    rows, warnings = [], []
    for prediction in predictions:
        article = article_map.get(prediction['doc_id'])
        if article is None:
            raise ValueError(f"Missing article: {prediction['doc_id']}")
        topics = [topic for topic in article['topics'] if topic['topic_id'] in prediction['required_topic_ids']]
        if [topic['topic_id'] for topic in topics] != prediction['required_topic_ids']:
            raise ValueError(f"{prediction['request_id']}: required topics must exist in source order")
        text = prediction['generated_text']
        sentences = split_units(text, topics)
        selected_facts = [fact for topic in topics for fact in facts_by_topic[(article['doc_id'], topic['topic_id'])]]
        decisions, nli_error = fact_coverage(sentences, selected_facts, classifier, threshold)
        per_topic = {topic['topic_id']: essential_coverage([fact for fact in decisions if fact['topic_id'] == topic['topic_id']])
                     for topic in topics}
        passed, structure = structural_completeness(text, topics)
        semantic = semantic_distribution(sentences, topics, tokenizer, judge)
        row = {key: prediction[key] for key in ('request_id', 'pair_id', 'doc_id', 'focus_topic_id', 'required_topic_ids', 'budget_tokens')}
        row.update(generated_text=text, output_tokens=len(tokenizer.encode(text, add_special_tokens=False)),
                   facts=decisions, essential_coverage_by_topic=per_topic, semantic=semantic,
                   structure=structure, errors={}, judge={'focus_relevance': {}})
        row['judge']['FF'] = judge_score(judge, 'FF', {'original_document': source_document(article), 'summary': text})
        row['judge']['RD'] = judge_score(judge, 'RD', {'summary': text})
        row['metrics'] = {
            'FEC': per_topic[prediction['focus_topic_id']],
            'BEC': essential_coverage([fact for fact in decisions if fact['topic_id'] != prediction['focus_topic_id']]),
            'BU': 100 * row['output_tokens'] / prediction['budget_tokens'], 'Comp.': passed,
            'FR': focus_rating(judge, row, article, prediction['focus_topic_id']),
            'FF': row['judge']['FF']['score'], 'RD': row['judge']['RD']['score'],
        }
        if nli_error:
            row['errors']['NLI'] = nli_error
        if semantic['error']:
            row['errors']['TG'] = semantic['error']
        for metric in ('FEC', 'BEC'):
            if row['metrics'][metric] is None:
                row['errors'][metric] = 'No verified essential facts or NLI evaluation failed'
        rows.append(row)
    pairs = evaluate_pairs(rows, article_map, judge)
    for row in rows:
        for focus, rating in row['judge']['focus_relevance'].items():
            if rating.get('error'):
                row['errors'][f'FR/{focus}'] = rating['error']
        for metric in ('FF', 'RD'):
            if row['judge'][metric].get('error'):
                row['errors'][metric] = row['judge'][metric]['error']
        warnings.extend(f"{row['request_id']}: {key}: {error}" for key, error in row['errors'].items())
    warnings.extend(f"{pair['pair_id']}: {key}: {error}" for pair in pairs for key, error in pair['errors'].items())
    summary = summarize(rows, pairs)
    return {'version': 'FocusAdapt-V2', **summary,
            'units': {'FEC': '%', 'BEC': '%', 'TG': 'pp', 'EG': 'pp', 'BU': '%', 'Comp.': 'passed/total',
                      'FR': '1–5', 'FF': '1–5', 'RD': '1–5', 'J-FG': 'score difference'},
            'by_budget': {str(budget): summarize([row for row in rows if row['budget_tokens'] == budget],
                                                [pair for pair in pairs if pair['budget_tokens'] == budget])
                          for budget in sorted({row['budget_tokens'] for row in rows})},
            'annotations': {'loaded': len(facts), 'verified': len(verified),
                            'used': len({fact['fact_id'] for row in rows for fact in row['facts']})},
            'warnings': warnings, 'requests': rows, 'pairs': pairs}


def print_report(result):
    print('FocusAdapt Evaluation V2')
    for metric in METRIC_ORDER:
        value = result['metrics'][metric]
        if metric == 'Comp.':
            print(f"Comp.: {value['passed']}/{value['total']}")
        else:
            eligible = result['eligibility'][metric]
            rendered = 'N/A' if value is None else f"{value:.4f} {result['units'][metric]}"
            print(f"{metric}: {rendered} (valid={eligible['valid']}/{eligible['total']})")
    for warning in result['warnings']:
        print(f'WARNING: {warning}')


def main():
    import yaml

    config = yaml.safe_load((PROJECT_ROOT / "configs/scoring.yaml").read_text())
    model_config = yaml.safe_load((PROJECT_ROOT / "configs/model_qwen3_4b.yaml").read_text())
    judge_config = config["glider"]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-config", type=Path, help="Validate explicit generator/tokenizer provenance")
    parser.add_argument("--predictions", required=True, type=Path)
    parser.add_argument("--gold-facts", required=True, type=Path)
    parser.add_argument("--articles", required=True, type=Path, help="Source articles JSONL for GLIDER and structure checks")
    parser.add_argument("--judge-device", help="GLIDER device; defaults to --device")
    parser.add_argument("--judge-dtype", choices=("auto", "float32", "float16", "bfloat16"), default="auto",
                        help="GLIDER precision; auto selects precision for the chosen device")
    parser.add_argument("--judge-max-length", type=int, default=judge_config["max_length"])
    parser.add_argument("--judge-max-new-tokens", type=int, default=judge_config["max_new_tokens"])
    parser.add_argument("--output-json", type=Path)
    parser.add_argument("--tokenizer-path", type=Path, default=PROJECT_ROOT / model_config["local_dir"])
    parser.add_argument("--nli-model", default=config["model_id"])
    parser.add_argument("--nli-revision", help="Exact commit SHA; required when overriding --nli-model.")
    parser.add_argument("--device", default=config["device"], help="auto (CUDA if available), cpu, cuda, or cuda:N")
    parser.add_argument("--threshold", type=float, default=config["threshold"])
    parser.add_argument("--batch-size", type=int, default=config["batch_size"])
    parser.add_argument("--max-length", type=int, default=config["max_length"], help="Reject longer NLI pairs; never truncate silently.")
    parser.add_argument("--cache-dir", type=Path, default=PROJECT_ROOT / config["cache_dir"])
    parser.add_argument("--local-files-only", action="store_true", help="Use only cached NLI/GLIDER files; Qwen tokenizer is always local.")
    args = parser.parse_args()
    try:
        output_path = args.output_json or args.predictions.with_suffix(".scores.json")
        inputs = [args.predictions, args.gold_facts, args.articles,
                  PROJECT_ROOT / "configs/scoring.yaml", PROJECT_ROOT / "configs/model_qwen3_4b.yaml"]
        if args.model_config:
            inputs.append(args.model_config)
        if output_path.resolve() in {path.resolve() for path in inputs}:
            raise ValueError("output-json must not overwrite an input file")
        input_identity = None
        if args.model_config:
            from .generation import check_model_config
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
        if not 0 < args.judge_max_new_tokens < args.judge_max_length:
            raise ValueError("GLIDER needs 0 < judge-max-new-tokens < judge-max-length")
        predictions, facts = read_jsonl(args.predictions), read_jsonl(args.gold_facts)
        articles = read_jsonl(args.articles)
        validate_inputs(predictions, facts)

        with redirect_stdout(sys.stderr):
            tokenizer, tokenizer_metadata = load_output_tokenizer(args.tokenizer_path, model_config)
            classifier = NLIClassifier(args.nli_model, revision, args.device, args.batch_size,
                                       args.max_length, args.cache_dir, args.local_files_only)
            judge = GliderJudge(judge_config["model_id"], judge_config["revision"],
                                args.judge_device or args.device, PROJECT_ROOT / judge_config["cache_dir"],
                                args.judge_max_length, args.judge_max_new_tokens, args.local_files_only,
                                dtype=args.judge_dtype)
            result = evaluate(predictions, facts, articles, tokenizer, classifier, judge, args.threshold)
        result["run"] = {
            "recorded_at_utc": utc_now(),
            "predictions": str(args.predictions.resolve()), "gold_facts": str(args.gold_facts.resolve()),
            "articles": str(args.articles.resolve()),
            "threshold": args.threshold, "nli": classifier.metadata, "glider": judge.metadata,
            "tokenizer": tokenizer_metadata, "rubric_version": RUBRIC_VERSION,
            "rubrics": RUBRICS, "criteria": CRITERIA,
            "input_sha256": {path.name + ":" + str(path.resolve()): digest(path.read_bytes())
                             for path in (args.predictions, args.gold_facts, args.articles)},
            "implementation_sha256": {name: digest((Path(__file__).parent / name).read_bytes())
                                      for name in ("score.py", "glider.py", "strong_baseline.py")},
        }
        if input_identity is not None:
            result["run"]["input_model_provenance"] = input_identity
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
        print_report(result)
        print(f"Detailed results: {output_path}")
    except (ValueError, OSError, RuntimeError) as error:
        parser.exit(2, f"Scoring error: {error}\n")


if __name__ == "__main__":
    main()
