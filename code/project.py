import hashlib
import json
import sys
from pathlib import Path

from final_project_M3.src import data, score
from final_project_M3.src.common import PREDICTION_FIELDS

ROOT = Path(__file__).resolve().parents[1]
M4 = ROOT / 'code/final_project_M4'
sys.path.insert(0, str(M4))
SLATE = json.loads((ROOT / 'code/slate.json').read_text())['models']
METHODS = ['M4', 'lead', *SLATE]


def requests(split):
    articles, raw = data.load_inputs(ROOT / 'data', split)
    rows = data.derive_requests(raw)
    if rows != score.read_jsonl(ROOT / 'data' / split / 'requests_all.jsonl'):
        raise ValueError('Derived requests do not match the published split')
    return articles, sorted(rows, key=lambda x: x['budget_tokens'])


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                     separators=(',', ':')).encode()).hexdigest()


def prediction(row):
    info = row['generation_metadata']
    plan = row.get('planning_metadata', {})
    def cost(field):
        if 'topics' in info:
            return sum(t[field] for t in info['topics'].values())
        return info.get(field, 0) + plan.get(field, 0)
    return {**{k: row[k] for k in PREDICTION_FIELDS}, 'generated_text': row['generated_text'],
            'input': cost('input_tokens'), 'generated': cost('generated_tokens'),
            'planning': plan.get('generated_tokens', 0),
            'calls': len(info.get('topics', {})) or (2 if plan else info.get('generation_calls', 1))}
