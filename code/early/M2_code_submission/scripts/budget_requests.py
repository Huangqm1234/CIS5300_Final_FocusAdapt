from copy import deepcopy
from collections import defaultdict

BUDGETS = (150, 250, 300, 500)
VERSION = 'four-budget-v1'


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
