from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import yaml

from src import m3_cli, plan_generate
from src.score import structural_completeness
from test_baselines import ROOT, Generator, Tokenizer, synthetic_inputs


class TwoStageGenerator(Generator):
    def generate_body(self, messages, cap):
        self.text = ("Keep A and C brief; give B detail. Omit examples." if not self.calls else
                     "### A\nFact A.\n\n### B\nDetailed fact B.\n\n### C\nFact C.  ")
        return super().generate_body(messages, cap)


class PlanGenerateTests(unittest.TestCase):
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
        self.assertEqual(record["plan"], "x" * 768)
        self.assertEqual(record["generated_text"], "x" * 147)
        self.assertFalse(record["parser_diagnostics"]["structure_ok"])

    def test_same_generator_two_calls_plan_saved_and_budget_enforced(self):
        tokenizer = Tokenizer()
        for budget in (150, 250, 300, 500):
            article, request = synthetic_inputs(budget)
            generator = TwoStageGenerator(tokenizer, "")
            record = plan_generate.generate_request(request, article, tokenizer, generator, "run")
            self.assertEqual(len(generator.calls), 2)
            self.assertEqual([c[1] for c in generator.calls], [768, budget - 3])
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
            argv = ["m3", "--no-thinking-plan", "--budget", "150", "--data-root", str(root), "--model-config", str(root / "config.yaml"),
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


if __name__ == "__main__":
    unittest.main()
