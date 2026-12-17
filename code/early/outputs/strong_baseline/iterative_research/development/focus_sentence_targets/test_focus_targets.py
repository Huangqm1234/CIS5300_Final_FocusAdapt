import unittest

from scripts.constrained_decoding import SectionConstraint, focus_sentence_target
from scripts.iterative_strong import build_messages
from scripts.score import PROJECT_ROOT
from scripts.strong_baseline import parse_sections
from scripts.token_budget import count_tokens
from tests.test_iterative_strong import EXPERIMENT
from tests.test_strong_baseline import article, requests


class FocusTargetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from transformers import AutoTokenizer
        cls.tokenizer = AutoTokenizer.from_pretrained(PROJECT_ROOT / "models/Qwen3-1.7B", local_files_only=True)

    def test_legacy_direct_experiments_with_null_decoder_still_build_prompts(self):
        experiment = dict(EXPERIMENT, decoder=None)
        for row in requests():
            self.assertEqual(build_messages(row, article(), experiment), build_messages(row, article(), EXPERIMENT))

    def test_prompt_and_decoder_resolve_the_same_budget_target(self):
        experiment = dict(EXPERIMENT, decoder={"focus_sentences": {"150": 2, "250": 4}},
                          user_template="{source}\n{user_request}\n{headings}\nFocus {focus}: {focus_sentences} distinct sentences.")
        for row in requests():
            target = focus_sentence_target(experiment["decoder"]["focus_sentences"], row["budget_tokens"])
            self.assertIn(f": {target} distinct sentences.", build_messages(row, article(), experiment)[1]["content"])
        self.assertEqual(focus_sentence_target(2, 250), 2)
        with self.assertRaises(ValueError):
            focus_sentence_target(0, 150)

    def test_targets_preserve_structure_and_budget_without_changing_future_reserve(self):
        t = self.tokenizer
        for budget, target in ((150, 2), (250, 4)):
            for count in (3, 4, 5):
                topics = [dict(topic_id=str(i), label=f"Topic {i}") for i in range(count)]
                topics[-1]["label"] = "Sizes, types and capacities of hydroelectric facilities"
                for focus in ("0", str(count - 1)):
                    mapped = SectionConstraint(t, topics, focus, budget, budget - 3, 0, t.eos_token_id,
                                               focus_sentences={"150": 2, "250": 4})
                    fixed = SectionConstraint(t, topics, focus, budget, budget - 3, 0, t.eos_token_id,
                                              focus_sentences=2)
                    self.assertEqual(mapped.future_reserve(), fixed.future_reserve())
                    body = t.encode("Water supports life.", add_special_tokens=False)
                    ids = []
                    while len(ids) < mapped.cap:
                        forced = mapped.forced_token(ids)
                        token = forced if forced is not None else body[(len(ids) - mapped.body_start) % len(body)]
                        ids.append(token)
                        if token == t.eos_token_id:
                            break
                    text = t.decode(ids, skip_special_tokens=True).strip()
                    sections, diagnostics = parse_sections(text, topics)
                    self.assertTrue(diagnostics["structure_ok"])
                    self.assertFalse(diagnostics["empty_body_topic_ids"])
                    self.assertEqual(ids[-1], t.eos_token_id)
                    self.assertLessEqual(count_tokens(t, text), budget)
                    for topic_id, section in sections.items():
                        self.assertEqual(section.count("Water supports life."), target if topic_id == focus else 1)


if __name__ == "__main__":
    unittest.main()
