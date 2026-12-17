import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
import unittest

from src import simple_baseline as simple, strong_v1 as v1, strong_v2 as v2
from src.cli import load_requests

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = Path(__file__).parent / "fixtures/baseline_regression.json"


def checksum(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


class Tokenizer:
    eos_token_id = 0

    def encode(self, text, add_special_tokens=False):
        return [ord(char) for char in text]

    def decode(self, tokens, skip_special_tokens=True):
        return "".join(chr(token) if token else ("" if skip_special_tokens else "<eos>")
                       for token in tokens)

    def apply_chat_template(self, messages, **kwargs):
        return json.dumps(messages, ensure_ascii=False) + "<think>\n\n</think>\n\n"


class Generator:
    

    def __init__(self, tokenizer, text, fill_cap=False):
        self.tokenizer = tokenizer
        self.text = text
        self.fill_cap = fill_cap
        self.calls = []
        self.model = SimpleNamespace(generation_config=SimpleNamespace(eos_token_id=[0]))

    def generate_body(self, messages, cap):
        self.calls.append((messages, cap))
        tokens = ([ord("x")] * cap if self.fill_cap else self.tokenizer.encode(self.text) + [0])
        assert len(tokens) <= cap
        prompt = self.tokenizer.apply_chat_template(messages)
        decoded = self.tokenizer.decode(tokens)
        return decoded.strip(), {
            "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
            "input_tokens": len(self.tokenizer.encode(prompt)),
            "generated_token_ids": tokens, "generated_tokens": len(tokens),
            "raw_generated_text": self.tokenizer.decode(tokens, skip_special_tokens=False),
            "decoded_body_before_strip": decoded, "cap_hit": len(tokens) >= cap,
            "finish_reason": "safety_cap" if self.fill_cap else "eos", "inference_seconds": 0,
        }


def synthetic_inputs(budget):
    article = {"doc_id": "doc", "title": "Example", "topics": [
        {"topic_id": topic, "label": topic.upper(), "text": f"Source for {topic}."}
        for topic in ("a", "b", "c")
    ]}
    request = {"request_id": "r1", "pair_id": "p1", "doc_id": "doc",
               "focus_topic_id": "b", "required_topic_ids": ["a", "b", "c"],
               "budget_tokens": budget, "user_request": "Explain B in more detail."}
    return article, request


def behavior_snapshot():
    snapshot = {}
    tokenizer = Tokenizer()
    for budget in (150, 250, 300, 500):
        article, request = synthetic_inputs(budget)
        for name, method in (("simple", simple), ("v1", v1), ("v2", v2)):
            for case in ("complete", "cap", "malformed"):
                if name == "simple":
                    text = "  Fact.  " if case == "complete" else "### A\nFact."
                else:
                    text = ("  ### A\nFact.\n\n### B\nFact.\n\n### C\nFact.  "
                            if case == "complete" else "### B\nFact.\n### A\nFact.\n### A\nAgain.")
                generator = Generator(tokenizer, text, fill_cap=case == "cap")
                options = {"mode": "strict"} if name == "simple" else {}
                record = method.generate_request(request, article, tokenizer, generator, "test", **options)
                record["generation_metadata"].pop("request_seconds")
                snapshot[f"{name}/{budget}/{case}"] = checksum({"record": record, "calls": generator.calls})
    for split in ("dev", "test"):
        for budget in (150, 250, 300, 500):
            articles, requests = load_requests(ROOT / "data", split, budget, None)
            prompts = {name: [method.build_messages(request, articles[request["doc_id"]])
                              for request in requests] for name, method in (("v1", v1), ("v2", v2))}
            snapshot[f"data/{split}/{budget}"] = checksum({"articles": articles, "requests": requests,
                                                           "strong_prompts": prompts})
    return snapshot


class BaselineTests(unittest.TestCase):
    def test_matches_pre_refactor_behavior(self):
        expected = json.loads(FIXTURE.read_text())
        actual = behavior_snapshot()
        self.assertEqual(set(actual), set(expected))
        for case in expected:
            with self.subTest(case=case):
                self.assertEqual(actual[case], expected[case])

    def test_simple_allocations_ignore_focus(self):
        article, request = synthetic_inputs(250)
        first = simple.section_plan(request, article, Tokenizer(), "strict")
        request["focus_topic_id"] = "a"
        self.assertEqual(first, simple.section_plan(request, article, Tokenizer(), "strict"))
        self.assertEqual([plan["target_tokens"] for plan in first], [84, 83, 83])

    def test_strong_prompts_do_not_read_gold_or_legacy_request(self):
        for method in (v1, v2):
            article, request = synthetic_inputs(150)
            expected = method.build_messages(request, article)
            article["facts"] = "GOLD_SECRET"
            request["user_request"] = "LEGACY_SECRET"
            self.assertEqual(method.build_messages(request, article), expected)


if __name__ == "__main__":
    unittest.main()
