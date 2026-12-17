from collections import defaultdict
from copy import deepcopy
from pathlib import Path

from .score import read_jsonl, require_text

BUDGETS = (150, 250, 300, 500)


def derive_requests(original):
    groups = defaultdict(list)
    for row in original:
        groups[row['doc_id']].append(row)
    result = []
    for doc, rows in groups.items():
        by_budget = {b: [r for r in rows if r['budget_tokens'] == b] for b in (150, 250)}
        if len(rows) != 4 or any(len(v) != 2 for v in by_budget.values()):
            raise ValueError(f'{doc}: expected two original pairs')
        base = by_budget[150]
        if len({r['focus_topic_id'] for r in base}) != 2:
            raise ValueError('Focus pair must contain two different topics')
        for budget in (150, 250):
            pair = by_budget[budget]
            if (len({r['pair_id'] for r in pair}) != 1 or
                    [r['focus_topic_id'] for r in pair] != [r['focus_topic_id'] for r in base] or
                    any(r['required_topic_ids'] != base[0]['required_topic_ids'] for r in pair)):
                raise ValueError('Original focus/topics/order differ across budgets')
        result.extend(deepcopy(rows))
        for budget in (300, 500):
            for row in base:
                new = deepcopy(row)
                old_phrase = 'Use at most 150 model tokens in total'
                if row['user_request'].count(old_phrase) != 1:
                    raise ValueError('Unexpected legacy budget wording')
                new['user_request'] = row['user_request'].replace(old_phrase, f'Use at most {budget} model tokens in total')
                for key in ('request_id', 'pair_id'):
                    if row[key].count('_b150_') != 1:
                        raise ValueError('Unexpected original ID format')
                    new[key] = row[key].replace('_b150_', f'_b{budget}_')
                new['budget_tokens'] = budget
                result.append(new)
    if len({r['request_id'] for r in result}) != len(result):
        raise ValueError('Duplicate derived request IDs')
    return result


def load_inputs(data_root, split):
    
    root = Path(data_root) / split
    articles, topic_owners = {}, {}
    for article in read_jsonl(root / "articles.jsonl"):
        require_text(article, ("doc_id", "title"), "article")
        doc = article["doc_id"]
        if doc in articles:
            raise ValueError(f"duplicate article doc_id: {doc}")
        if not isinstance(article.get("topics"), list) or not article["topics"]:
            raise ValueError(f"{doc}: topics must be a non-empty list")
        for topic in article["topics"]:
            if not isinstance(topic, dict):
                raise ValueError(f"{doc}: each topic must be an object")
            require_text(topic, ("topic_id", "label", "text"), doc)
            if topic["topic_id"] in topic_owners:
                raise ValueError(f"duplicate topic_id: {topic['topic_id']}")
            if "\n" in topic["label"] or "\r" in topic["label"]:
                raise ValueError(f"{doc}: topic label must be a single line")
            topic_owners[topic["topic_id"]] = doc
        articles[doc] = article
    requests = read_jsonl(root / "requests.jsonl")
    if not requests:
        raise ValueError("requests file is empty")
    ids, pairs = set(), defaultdict(list)
    for request in requests:
        require_text(request, ("request_id", "pair_id", "doc_id", "focus_topic_id", "user_request"), "request")
        rid = request["request_id"]
        if rid in ids:
            raise ValueError(f"duplicate request_id: {rid}")
        ids.add(rid)
        topics = request.get("required_topic_ids")
        if (not isinstance(topics, list) or not topics
                or any(not isinstance(t, str) or not t for t in topics) or len(topics) != len(set(topics))):
            raise ValueError(f"{rid}: required_topic_ids must be unique non-empty strings")
        if request["doc_id"] not in articles:
            raise ValueError(f"{rid}: missing article {request['doc_id']}")
        source_topics = [t["topic_id"] for t in articles[request["doc_id"]]["topics"] if t["topic_id"] in topics]
        if source_topics != topics:
            raise ValueError(f"{rid}: missing topic IDs or required topics are not in source order")
        if request["focus_topic_id"] not in topics:
            raise ValueError(f"{rid}: focus_topic_id is not required")
        budget = request.get("budget_tokens")
        if type(budget) is not int or budget <= 0:
            raise ValueError(f"{rid}: budget_tokens must be a positive integer")
        if request.get("budget_scope", "answer_including_section_headings") != "answer_including_section_headings":
            raise ValueError(f"{rid}: unsupported budget_scope")
        pairs[request["pair_id"]].append(request)
    for pair_id, rows in pairs.items():
        if len(rows) != 2 or rows[0]["focus_topic_id"] == rows[1]["focus_topic_id"]:
            raise ValueError(f"{pair_id}: expected exactly two requests with different focus topics")
        if any(rows[0][key] != rows[1][key] for key in ("doc_id", "budget_tokens", "required_topic_ids")):
            raise ValueError(f"{pair_id}: mismatched doc/budget/topics")
    return articles, requests


def select_pairs(requests, max_pairs=None):
    if max_pairs is None:
        return requests
    if type(max_pairs) is not int or max_pairs <= 0:
        raise ValueError("max-pairs must be a positive integer")
    pair_ids = list(dict.fromkeys(row["pair_id"] for row in requests))[:max_pairs]
    return [row for row in requests if row["pair_id"] in pair_ids]
