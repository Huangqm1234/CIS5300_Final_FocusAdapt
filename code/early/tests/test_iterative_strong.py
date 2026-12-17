from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from scripts import iterative_strong as research
from tests.test_strong_baseline import Tokenizer, FakeGenerator, article, requests


EXPERIMENT = dict(id="fixture", method="direct-prompt-screen",
                  system_prompt="Use the source.",
                  user_template="{title}\n{source}\n{user_request}\n{headings}\n{focus}\n{budget}")


class ResearchTests(unittest.TestCase):
    def test_full_source_original_request_and_focus_without_annotation_fields(self):
        for row in requests():
            text = str(research.build_messages(row, article(), EXPERIMENT))
            self.assertNotIn("SECRET_GOLD", text)
            self.assertIn(row["user_request"], text)
            for topic in article()["topics"]:
                self.assertIn(topic["text"], text)
                self.assertIn(topic["label"], text)

    def test_one_call_and_literal_output_no_structure_repair(self):
        for text in ("### Topic 0\nLong first section without later headings", "### Topic 0\nIncomplete"):
            generator = FakeGenerator(text)
            result = research.generate_request(requests()[0], article(), Tokenizer(), generator, EXPERIMENT, "run")
            self.assertEqual(len(generator.calls), 1)
            self.assertEqual(result["generated_text"], text)
            self.assertEqual(len(result["parser_diagnostics"]["missing_topic_ids"]), 2)

    def test_raw_text_prompt_and_parser_tampering_detected_before_resume(self):
        row = requests()[0]
        result = research.generate_request(row, article(), Tokenizer(), FakeGenerator(), EXPERIMENT, "run")
        def validate(r):
            research.validate_records([r], [row], {"doc": article()}, Tokenizer(), EXPERIMENT, "run")
        validate(result)
        for change in (lambda r: r.update(generated_text=r["generated_text"] + "."),
                       lambda r: r["generation_metadata"].update(generation_calls=2),
                       lambda r: r.update(topic_sections={}),
                       lambda r: r["generation_metadata"].update(prompt_sha256="wrong")):
            edited = deepcopy(result)
            change(edited)
            with self.assertRaises(ValueError):
                validate(edited)

    def test_historical_outputs_protected(self):
        with self.assertRaisesRegex(ValueError, "protected"):
            research.run_generation(research.PROJECT_ROOT / "outputs/strong_baseline/old.jsonl",
                                    [], {}, None, {}, {}, {}, "run")

    def test_invalid_completion_retains_exact_raw_generation_for_failure_artifact(self):
        generator = FakeGenerator("x" * 160)
        with self.assertRaises(ValueError) as context:
            research.generate_request(requests()[0], article(), Tokenizer(), generator, EXPERIMENT, "run")
        self.assertEqual(context.exception.generated_record["generated_text"], "x" * 160)
        self.assertEqual(len(context.exception.generated_record["generation_metadata"]["generated_token_ids"]), 161)

    def test_targeted_screen_selects_whole_pairs_in_original_order(self):
        rows = requests()
        selected = research.select_experiment_requests(rows, {"pair_ids": ["p250"]})
        self.assertEqual(selected, rows[2:])
        with self.assertRaisesRegex(ValueError, "unknown pair"):
            research.select_experiment_requests(rows, {"pair_ids": ["not-dev"]})

    def test_invalid_raw_generation_is_saved_before_run_aborts(self):
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "predictions.jsonl"
            with patch.object(research, "RESEARCH_ROOT", Path(temporary)), \
                    patch.object(research, "check_model_config", return_value=(Path("local"), {})), \
                    patch.object(research, "Generator", return_value=FakeGenerator("x" * 160)), \
                    patch("scripts.smoke_test_qwen3.environment_info", return_value={}):
                with self.assertRaisesRegex(ValueError, "exceeded cap"):
                    research.run_generation(output, requests()[:2], {"doc": article()}, Tokenizer(), {},
                                            EXPERIMENT, {"fixture": True}, "run")
            failed = json.loads(output.with_suffix(".failed-attempt-001.json").read_text())
            self.assertEqual(failed["status"], "invalid")
            self.assertEqual(failed["record"]["generated_text"], "x" * 160)
            self.assertFalse(output.exists())
            metadata = json.loads(output.with_suffix(".jsonl.meta.json").read_text())
            self.assertEqual(metadata["status"], "failed")
            self.assertEqual(metadata["completed_requests"], 0)
