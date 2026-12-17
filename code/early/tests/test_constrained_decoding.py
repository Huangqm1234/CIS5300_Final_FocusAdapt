from pathlib import Path
import unittest
from unittest.mock import Mock, patch

from scripts.constrained_decoding import ConstrainedGenerator, SectionConstraint
from scripts.strong_baseline import parse_sections
from scripts.token_budget import count_tokens


class ConstraintTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from transformers import AutoTokenizer
        cls.tokenizer = AutoTokenizer.from_pretrained(Path(__file__).resolve().parents[1] / "models/Qwen3-1.7B",
                                                     local_files_only=True, trust_remote_code=False)

    def simulate(self, topics, budget, focus, endless=False):
        t = self.tokenizer
        c = SectionConstraint(t, topics, focus, budget, budget - 3, 0, t.eos_token_id)
        ids, word_index = [], 0
        words = t.encode("The motor converts electrical energy into mechanical motion.", add_special_tokens=False)
        while len(ids) < c.cap:
            forced = c.forced_token(ids)
            if forced is not None:
                token = forced
                if c.queue_kind == "heading":
                    word_index = 0
            else:
                token = t.encode(" substance", add_special_tokens=False)[0] if endless else words[word_index % len(words)]
                word_index += 1
            ids.append(token)
            if token == t.eos_token_id:
                break
        return c, ids, t.decode(ids, skip_special_tokens=True).strip()

    def test_budgets_counts_long_labels_and_source_order_focus_swaps(self):
        for budget in (150, 250):
            for n in (3, 4, 5):
                topics = [dict(topic_id=str(i), label=f"Topic {i}") for i in range(n)]
                topics[-1]["label"] = "Sizes, types and capacities of hydroelectric facilities"
                for focus in ("0", str(n - 1)):
                    c, ids, text = self.simulate(topics, budget, focus)
                    sections, d = parse_sections(text, topics)
                    self.assertEqual(len(sections), n)
                    self.assertTrue(d["structure_ok"])
                    self.assertFalse(d["empty_body_topic_ids"])
                    self.assertTrue(all(d["section_sentence_complete"].values()))
                    self.assertEqual("".join(sections.values()), text)
                    self.assertLessEqual(count_tokens(self.tokenizer, text), budget)
                    self.assertEqual(ids[-1], self.tokenizer.eos_token_id)
                    self.assertTrue(all(s["kind"] in ("heading", "eos", "deadline_punctuation") for s in c.steps))

    def test_endless_body_forces_online_deadline_and_never_inserts_words(self):
        topics = [dict(topic_id=str(i), label=f"Topic {i}") for i in range(5)]
        for budget in (150, 250):
            c, ids, text = self.simulate(topics, budget, "4", endless=True)
            sections, d = parse_sections(text, topics)
            self.assertTrue(d["structure_ok"])
            self.assertFalse(d["empty_body_topic_ids"])
            self.assertLessEqual(count_tokens(self.tokenizer, text), budget)
            self.assertTrue(any(e["reason"] == "deadline_punctuation" for e in c.events))
            for section in sections.values():
                body = "\n".join(section.splitlines()[1:]).strip()
                self.assertEqual(body.replace("substance", "").replace(".", "").strip(), "")

    def test_reject_infeasible_heading_overhead_before_model_call(self):
        with self.assertRaisesRegex(ValueError, "cannot fit"):
            SectionConstraint(self.tokenizer, [dict(topic_id="x", label="long " * 150)], "x", 150, 147, 0,
                              self.tokenizer.eos_token_id)

    def test_deadline_period_after_single_initial_transitions_once(self):
        t = self.tokenizer
        c = SectionConstraint(t, [dict(topic_id="a", label="A")], "a", 150, 147, 0, t.eos_token_id)
        ids = []
        while c.queue:
            ids.append(c.forced_token(ids))
        self.assertIsNone(c.forced_token(ids))
        ids += t.encode("C", add_special_tokens=False)
        c.cap = len(ids) + 2
        ids.append(c.forced_token(ids))
        self.assertEqual(ids[-1], c.period[0])
        self.assertEqual(c.forced_token(ids), t.eos_token_id)
        self.assertEqual(sum(e["reason"] == "deadline_punctuation" for e in c.events), 1)

    def test_whitespace_does_not_count_as_second_focus_sentence(self):
        t = self.tokenizer
        c = SectionConstraint(t, [dict(topic_id="a", label="A")], "a", 150, 147, 0, t.eos_token_id)
        ids = []
        while c.queue:
            ids.append(c.forced_token(ids))
        self.assertIsNone(c.forced_token(ids))
        ids += t.encode("A fact.", add_special_tokens=False)
        self.assertIsNone(c.forced_token(ids))
        ids += t.encode(" ", add_special_tokens=False)
        self.assertIsNone(c.forced_token(ids))
        self.assertEqual(c.sentence_count, 1)

    def test_logits_mask_prevents_model_heading_escape_and_empty_body(self):
        import torch
        t = self.tokenizer
        c = SectionConstraint(t, [dict(topic_id="a", label="A")], "a", 150, 147, 0, t.eos_token_id)
        ids = []
        while c.queue:
            ids.append(c.forced_token(ids))
        scores = torch.full((1, len(t)), -100.0)
        scores[0, t.eos_token_id] = 100
        scores[0, t.encode("<think>", add_special_tokens=False)[0]] = 110
        scores[0, t.encode("\n", add_special_tokens=False)[0]] = 90
        good = t.encode("Water", add_special_tokens=False)[0]
        scores[0, good] = 10
        result = c(torch.tensor([ids]), scores)
        self.assertEqual(int(result.argmax()), good)

    def test_constrained_wrapper_invokes_generate_once_without_separate_forwards(self):
        import torch
        t = self.tokenizer
        generator = ConstrainedGenerator.__new__(ConstrainedGenerator)
        generator.tokenizer, generator.torch, generator.device = t, torch, torch.device("cpu")
        generator.decoding = dict(do_sample=False, num_beams=1, repetition_penalty=1.0)
        generator.model = Mock()
        generator.model.config.max_position_embeddings = 4096
        generator.model.generation_config.eos_token_id = t.eos_token_id
        text = "### A\nWater flows.\n\n### B\nA motor rotates.\n\n### C\nEnzymes catalyze reactions."
        new_ids = t.encode(text, add_special_tokens=False) + [t.eos_token_id]
        def generate(**kwargs):
            self.assertEqual(len(kwargs["logits_processor"]), 1)
            return torch.cat([kwargs["input_ids"], torch.tensor([new_ids])], dim=1)
        generator.model.generate.side_effect = generate
        topics = [dict(topic_id=label, label=label) for label in "ABC"]
        with patch.object(torch.cuda, "synchronize"):
            actual, audit = generator.generate_constrained([dict(role="user", content="Explain the source.")],
                                                           147, topics, "B", 150, dict(focus_sentences=2))
        self.assertEqual(generator.model.generate.call_count, 1)
        generator.model.forward.assert_not_called()
        self.assertEqual(actual, text)
        self.assertEqual(audit["generated_token_ids"], new_ids)

    def test_early_period_requires_model_support_and_a_plausible_clause_end(self):
        import torch
        t = self.tokenizer
        for body, focus, expected_period in (("Water sustains living organisms", "other", True),
                                             ("Water is essential for", "other", False),
                                             ("Water sustains living organisms", "a", False)):
            c = SectionConstraint(t, [dict(topic_id="a", label="A")], focus, 150, 147, 0,
                                  t.eos_token_id, background_period_margin=2.0)
            ids = []
            while c.queue:
                ids.append(c.forced_token(ids))
            self.assertIsNone(c.forced_token(ids))
            ids += t.encode(body, add_special_tokens=False)
            scores = torch.full((1, len(t)), -100.0)
            continuation = t.encode(" and", add_special_tokens=False)[0]
            scores[0, continuation] = 10
            scores[0, c.period[0]] = 8.5
            result = c(torch.tensor([ids]), scores)
            self.assertEqual(int(result.argmax()), c.period[0] if expected_period else continuation)
            if expected_period:
                self.assertEqual(c.steps[-1]["kind"], "model_supported_period")

    def test_decimal_period_waits_for_digit_continuation_but_year_can_end_sentence(self):
        t = self.tokenizer
        for body, continuation, should_end in (("The age is 3.", "8", False),
                                                ("The work began in 1956.", "\n", True)):
            c = SectionConstraint(t, [dict(topic_id="a", label="A")], "other", 150, 147, 0, t.eos_token_id)
            ids = []
            while c.queue:
                ids.append(c.forced_token(ids))
            c.forced_token(ids)
            ids += t.encode(body, add_special_tokens=False)
            token = c.forced_token(ids, continuation=continuation)
            self.assertEqual(token == t.eos_token_id, should_end)

    def test_newline_period_token_supports_plain_period_transition(self):
        import torch
        t = self.tokenizer
        c = SectionConstraint(t, [dict(topic_id="a", label="A")], "other", 150, 147, 0,
                              t.eos_token_id, background_period_margin=2.0)
        ids = []
        while c.queue:
            ids.append(c.forced_token(ids))
        c.forced_token(ids)
        ids += t.encode("Water sustains living organisms", add_special_tokens=False)
        scores = torch.full((1, len(t)), -100.0)
        scores[0, t.encode(".\n\n", add_special_tokens=False)[0]] = 10
        scores[0, t.encode(" and", add_special_tokens=False)[0]] = 9
        scores[0, c.period[0]] = 1
        result = c(torch.tensor([ids]), scores)
        self.assertEqual(int(result.argmax()), c.period[0])
        self.assertEqual(c.events[-1]["period_logit"], 10)

    def test_focus_and_background_closure_thresholds_are_model_driven_not_token_quotas(self):
        t = self.tokenizer
        for focus, expected in (("a", False), ("other", True)):
            c = SectionConstraint(t, [dict(topic_id="a", label="A")], focus, 150, 147, 0,
                                  t.eos_token_id, background_period_margin=6.0, focus_period_margin=4.0)
            ids = []
            while c.queue:
                ids.append(c.forced_token(ids))
            c.forced_token(ids)
            ids += t.encode("Water sustains living organisms", add_special_tokens=False)
            self.assertEqual(c.record_supported_period(ids, 10.0, 5.0), expected)
