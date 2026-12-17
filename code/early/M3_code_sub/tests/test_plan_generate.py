from contextlib import redirect_stdout
from io import StringIO
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch
import yaml

from src import generation, m3_cli, plan_generate
from src.score import structural_completeness
ROOT = Path(__file__).resolve().parents[1]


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


class TwoStageGenerator(Generator):
    def generate_body(self, messages, cap):
        self.text = ("Keep A and C brief; give B detail. Omit examples." if not self.calls else
                     "### A\nFact A.\n\n### B\nDetailed fact B.\n\n### C\nFact C.  ")
        return super().generate_body(messages, cap)


class PlanGenerateTests(unittest.TestCase):
    def setUp(self):

        native = patch("src.plan_generate.generate_plan",
                       side_effect=lambda generator, messages, cap: generator.generate_body(messages, cap))
        self.native = native.start()
        self.addCleanup(native.stop)

    def test_source_paragraph_display_preserves_text_including_unmarked_tail(self):
        topic = {"text": "First. Second. Tail.", "paragraphs": [
            {"start_char": 0, "end_char": 6, "heading_path": ["Part A"]},
            {"start_char": 7, "end_char": 14, "heading_path": []}]}
        expected = "\n\nSource subsection: Part A\nFirst. \n\nSecond. Tail."
        self.assertEqual(plan_generate.source_with_paragraphs(topic), expected)
        topic["paragraphs"][0]["gold"] = "SECRET_ANNOTATION"
        self.assertEqual(plan_generate.source_with_paragraphs(topic), expected)

    def test_capped_plan_and_summary_are_saved_without_retry_or_repair(self):
        article, request = synthetic_inputs(150)
        tokenizer = Tokenizer()
        generator = Generator(tokenizer, "", fill_cap=True)
        record = plan_generate.generate_request(request, article, tokenizer, generator, "run")
        self.assertEqual(len(generator.calls), 2)
        self.assertTrue(record["planning_metadata"]["cap_hit"])
        self.assertEqual(record["plan"], "x" * 3072)
        self.assertEqual(record["generated_text"], "x" * 147)
        self.assertFalse(record["parser_diagnostics"]["structure_ok"])

    def test_same_generator_two_calls_plan_saved_and_budget_enforced(self):
        tokenizer = Tokenizer()
        for budget in (150, 250, 300, 500):
            article, request = synthetic_inputs(budget)
            generator = TwoStageGenerator(tokenizer, "")
            record = plan_generate.generate_request(request, article, tokenizer, generator, "run")
            self.assertEqual(len(generator.calls), 2)
            self.assertIs(self.native.call_args.args[0], generator)
            self.assertEqual([c[1] for c in generator.calls], [3072, budget - 3])
            self.assertIn(record["plan"], generator.calls[1][0][1]["content"])
            self.assertNotIn(record["plan"], record["generated_text"])
            self.assertTrue(record["generated_text"].endswith("  "))
            self.assertLessEqual(len(tokenizer.encode(record["generated_text"])), budget)
            self.assertEqual(record["generation_metadata"]["generation_calls"], 2)
            self.assertEqual(record["planning_metadata"]["decoded_body_before_strip"], record["plan"])
            self.assertTrue(structural_completeness(record["generated_text"], article["topics"])[0])

    def test_annotation_fields_never_enter_either_prompt(self):
        article, request = synthetic_inputs(150)
        tokenizer, prompts = Tokenizer(), plan_generate.load_prompts()
        before = [plan_generate.build_messages(request, article, tokenizer, prompts, plan=plan)
                  for plan in (None, "The generated plan.")]
        article["facts"] = request["gold"] = "GOLD_SECRET"
        for topic in article["topics"]:
            topic.update(facts="GOLD_SECRET", is_essential="GOLD_SECRET")
        after = [plan_generate.build_messages(request, article, tokenizer, prompts, plan=plan)
                 for plan in (None, "The generated plan.")]
        self.assertEqual(before, after)
        self.assertNotIn("GOLD_SECRET", json.dumps(after))

    def test_cli_train_pair_without_any_fact_file(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "train").mkdir()
            article, request = synthetic_inputs(150)
            paired = dict(request, request_id="r2", focus_topic_id="a")
            (root / "train/articles.jsonl").write_text(json.dumps(article) + "\n")
            (root / "train/requests.jsonl").write_text("\n".join(map(json.dumps, (request, paired))))
            config = yaml.safe_load((ROOT / "configs/model_qwen3_4b.yaml").read_text())
            config["local_dir"] = str(root)
            (root / "config.yaml").write_text(yaml.safe_dump(config))
            for filename in ("tokenizer.json", "tokenizer_config.json"):
                (root / filename).write_text("{}")
            tokenizer = Tokenizer()
            generator = TwoStageGenerator(tokenizer, "")
            generator.dtype = "mock"
            generator.runtime_metrics = lambda: {}
            argv = ["m3", "--split", "train", "--budget", "150", "--data-root", str(root), "--model-config", str(root / "config.yaml"),
                    "--output-dir", str(root / "output")]
            with (patch.object(sys, "argv", argv), redirect_stdout(StringIO()),
                  patch("src.m3_cli.load_output_tokenizer", return_value=(tokenizer, {})),
                  patch("src.m3_cli.check_model_config", return_value=(root, {})),
                  patch("src.m3_cli.Generator", return_value=generator)):
                m3_cli.main()
            records = [json.loads(line) for line in (root / "output/plan.jsonl").read_text().splitlines()]
            metadata = json.loads((root / "output/plan.jsonl.meta.json").read_text())
            self.assertEqual(len(records), 2)
            self.assertEqual(len(generator.calls), 4)
            self.assertEqual(metadata["status"], "complete")
            self.assertEqual(metadata["identity"]["split"], "train")
            self.assertEqual(metadata["identity"]["selected_request_ids"], ["r1", "r2"])


class PlanTokenizer:
    pad_token_id = 4

    def convert_tokens_to_ids(self, token):
        return 2

    def decode(self, ids, skip_special_tokens):
        words = {1: "reasoning", 2: "</think>", 3: "  selected facts  ", 4: ""}
        return "".join(words[i] for i in ids)

    def apply_chat_template(self, messages, **options):
        assert options["enable_thinking"] is True
        return "thinking prompt"

    def __call__(self, prompt, **options):
        class Inputs(dict):
            def to(self, device):
                return self
        return Inputs(input_ids=torch.tensor([[9]]))


class ThinkingPlanTests(unittest.TestCase):
    def test_unfinished_reasoning_is_not_mislabeled_as_a_plan(self):
        reasoning, plan, closed = generation.split_plan(PlanTokenizer(), [1, 1])
        self.assertEqual(reasoning, "reasoningreasoning")
        self.assertEqual(plan, "")
        self.assertFalse(closed)

    def test_single_native_call_preserves_plan_and_records_decoding(self):
        model = SimpleNamespace(config=SimpleNamespace(max_position_embeddings=100),
                                generation_config=SimpleNamespace(eos_token_id=4),
                                generate=Mock(return_value=torch.tensor([[9, 1, 2, 3, 4]])))
        runtime = SimpleNamespace(manual_seed=Mock(), inference_mode=torch.inference_mode,
                                  cuda=SimpleNamespace(synchronize=Mock()))
        generator = SimpleNamespace(tokenizer=PlanTokenizer(), torch=runtime, device="cpu", model=model)
        plan, audit = generation.generate_plan(generator, [], 20)
        self.assertEqual(model.generate.call_count, 1)
        self.assertEqual(plan, "  selected facts  ")
        self.assertTrue(audit["plan_complete"])
        self.assertEqual(audit["seed"], 0)
        config = model.generate.call_args.kwargs["generation_config"]
        self.assertTrue(config.do_sample)
        self.assertEqual(config.max_new_tokens, 20)
        self.assertEqual(config.temperature, 0.6)


if __name__ == "__main__":
    unittest.main()
