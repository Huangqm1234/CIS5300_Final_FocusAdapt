from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

from scripts import simple_baseline, strong_baseline as strong
from scripts.score import evaluate, validate_inputs


class Tokenizer:
    def encode(self, text, add_special_tokens=False):
        assert add_special_tokens is False
        return [ord(c) for c in text]

    def decode(self, ids, skip_special_tokens=True):
        return "".join(("" if skip_special_tokens else "<eos>") if i == 0 else chr(i) for i in ids)

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True, enable_thinking=False):
        assert not tokenize and add_generation_prompt and not enable_thinking
        return json.dumps(messages) + "<think>\n\n</think>\n\n"


def article(count=3):
    return {"doc_id": "doc", "title": "Source title", "annotation": "SECRET_GOLD",
            "topics": [{"topic_id": f"t{i}", "label": f"Topic {i}", "text": f"Original passage {i}."}
                       for i in range(count)]}


def requests(count=3):
    return [{"request_id": f"r{budget}_{focus}", "pair_id": f"p{budget}", "doc_id": "doc",
             "focus_topic_id": focus, "required_topic_ids": [f"t{i}" for i in range(count)],
             "budget_tokens": budget, "user_request": f"Give extra detail to {focus}.",
             "annotation": "SECRET_GOLD"}
            for budget in (150, 250) for focus in ("t0", "t1")]


def answer(count=3):
    return "\n\n".join(f"### Topic {i}\nFact {i}." for i in range(count))


class FakeGenerator:
    dtype, device = "mock", "mock-cuda"

    def __init__(self, text=None, fill_cap=False):
        self.text = answer() if text is None else text
        self.fill_cap, self.calls = fill_cap, []
        self.tokenizer = Tokenizer()

    def generate_body(self, messages, cap):
        self.calls.append((messages, cap))
        decoded = "x" * cap if self.fill_cap else self.text
        ids = [ord(c) for c in decoded] + ([] if self.fill_cap else [0])
        prompt = self.tokenizer.apply_chat_template(messages)
        return decoded.strip(), {
            "prompt_sha256": strong.digest(prompt.encode()), "input_tokens": len(self.tokenizer.encode(prompt)),
            "generated_token_ids": ids, "generated_tokens": len(ids),
            "raw_generated_text": self.tokenizer.decode(ids, False), "decoded_body_before_strip": decoded,
            "cap_hit": len(ids) >= cap, "finish_reason": "safety_cap" if self.fill_cap else "eos",
            "inference_seconds": 0.01,
        }


class ParserTests(unittest.TestCase):
    def test_ordered_three_four_five_sections_are_exact_nonoverlapping_substrings(self):
        for count in (3, 4, 5):
            with self.subTest(count=count):
                text = answer(count)
                sections, diagnostic = strong.parse_sections(text, article(count)["topics"])
                self.assertTrue(diagnostic["structure_ok"])
                self.assertEqual(list(sections), [f"t{i}" for i in range(count)])
                self.assertEqual("".join(sections.values()), text)
                last_end = 0
                for topic, span in diagnostic["section_spans"].items():
                    self.assertEqual(span["start"], last_end)
                    self.assertEqual(sections[topic], text[span["start"]:span["end"]])
                    last_end = span["end"]

    def test_line_endings_and_trailing_horizontal_space_preserved(self):
        text = "### Topic 0  \r\nA.\r\n\r\n### Topic 1\t\r\nB.\r\n### Topic 2\r\nC."
        sections, d = strong.parse_sections(text, article()["topics"])
        self.assertTrue(d["structure_ok"])
        self.assertEqual("".join(sections.values()), text)
        self.assertTrue(sections["t0"].startswith("### Topic 0  \r\n"))

    def test_missing_and_malformed_headings_never_absorb_unknown_sections(self):
        for heading in ("### Typo", "## Topic 1", " ### Topic 1", "###Topic 1", "**Topic 1**", "Topic 1:"):
            with self.subTest(heading=heading):
                text = f"Preamble.\n### Topic 0\nA.\n{heading}\nDO NOT ASSIGN THIS.\n### Topic 2\nC."
                sections, d = strong.parse_sections(text, article()["topics"])
                self.assertEqual(list(sections), ["t0", "t2"])
                self.assertEqual(d["missing_topic_ids"], ["t1"])
                self.assertEqual(sections["t0"], "### Topic 0\nA.\n")
                self.assertFalse(d["structure_ok"])
                self.assertEqual(len(d["extra_headings"]), 1)
                self.assertIn("DO NOT ASSIGN THIS.", "".join(s["text"] for s in d["unassigned_text"]))
                self.assertEqual(d["unassigned_text"][0]["text"], "Preamble.\n")

    def test_duplicate_heading_invalidates_all_occurrences_of_that_topic(self):
        text = "### Topic 0\nA.\n### Topic 1\nB1.\n### Topic 1\nB2.\n### Topic 2\nC."
        sections, d = strong.parse_sections(text, article()["topics"])
        self.assertEqual(list(sections), ["t0", "t2"])
        self.assertEqual(d["duplicate_heading_ids"], ["t1"])
        self.assertEqual(d["duplicate_heading_occurrences"], 1)
        self.assertEqual(d["unparseable_topic_ids"], ["t1"])
        self.assertEqual(d["missing_topic_ids"], [])
        self.assertFalse(d["out_of_order"])
        self.assertIn("B1.", "".join(s["text"] for s in d["unassigned_text"]))
        self.assertIn("B2.", "".join(s["text"] for s in d["unassigned_text"]))

    def test_reordered_headings_are_all_unparseable(self):
        for text in ("### Topic 1\nB.\n### Topic 0\nA.\n### Topic 2\nC.",
                     "### Topic 0\nA.\n### Topic 1\nB.\n### Topic 0\nAgain."):
            sections, d = strong.parse_sections(text, article()["topics"])
            self.assertEqual(sections, {})
            self.assertTrue(d["out_of_order"])
            self.assertEqual("".join(s["text"] for s in d["unassigned_text"]), text)

    def test_no_canonical_headings_keeps_all_text_unassigned(self):
        for text in ("This is a complete but unstructured explanation.", "", "### Other\nUnknown."):
            sections, d = strong.parse_sections(text, article()["topics"])
            self.assertEqual(sections, {})
            self.assertEqual(d["missing_topic_ids"], ["t0", "t1", "t2"])
            self.assertEqual("".join(s["text"] for s in d["unassigned_text"]), text)

    def test_cap_cut_missing_last_topic_and_heading_only_body_are_retained(self):
        text = "### Topic 0\nA fact.\n### Topic 1\nAn unfinished"
        sections, d = strong.parse_sections(text, article()["topics"])
        self.assertEqual(d["missing_topic_ids"], ["t2"])
        self.assertFalse(d["section_sentence_complete"]["t1"])
        self.assertEqual("".join(sections.values()), text)
        _, d = strong.parse_sections("### Topic 0\n### Topic 1\nFact.", article()["topics"])
        self.assertEqual(d["empty_body_topic_ids"], ["t0"])

    def test_repeated_body_lines_and_extra_code_fence_are_observable(self):
        text = "### Topic 0\nSame.\nSame.\n```\nUnassigned.\n### Topic 1\nOther."
        sections, d = strong.parse_sections(text, article()["topics"])
        self.assertEqual(d["repeated_body_line_count"], 1)
        self.assertNotIn("Unassigned.", "".join(sections.values()))
        self.assertEqual(len(d["extra_headings"]), 1)


class GenerationTests(unittest.TestCase):
    def test_one_call_per_request_global_caps_no_equal_allocation_or_repair(self):
        for budget in (150, 250):
            for count in (3, 4, 5):
                row = requests(count)[0]; row["budget_tokens"] = budget
                generator = FakeGenerator(answer(count))
                with patch.object(simple_baseline, "section_plan", side_effect=AssertionError("no allocation")), \
                        patch.object(simple_baseline, "equal_allocations", side_effect=AssertionError("no allocation")):
                    result = strong.generate_request(row, article(count), Tokenizer(), generator, "fingerprint")
                self.assertEqual(len(generator.calls), 1)
                self.assertEqual(generator.calls[0][1], budget - 3)
                self.assertEqual(result["generation_metadata"]["generation_calls"], 1)
                self.assertEqual(result["generated_text"], answer(count))
                self.assertEqual(result["generation_metadata"]["actual_output_tokens"], len(answer(count)))
                self.assertLessEqual(len(result["generated_text"]), budget)
                validate_inputs([result], [])

    def test_prompt_contains_same_full_source_request_and_no_gold_or_per_topic_budgets(self):
        row, source = requests()[0], article()
        messages = strong.build_messages(row, source)
        text = "\n".join(m["content"] for m in messages)
        expected_source = "\n\n".join(f"### {t['label']}\n{t['text']}" for t in source["topics"])
        self.assertIn(expected_source, text)
        self.assertIn(row["user_request"], text)
        self.assertIn(source["title"], text)
        self.assertIn("Total answer budget: 150", text)
        self.assertIn("147 new tokens", text)
        for forbidden in ("SECRET_GOLD", "B/K", "Equal section", "Equal slot", "50 tokens", "30 tokens"):
            self.assertNotIn(forbidden, text)
        self.assertIn("No introduction", text)

    def test_display_count_excludes_prompt_and_eos_but_includes_all_heading_text(self):
        generator = FakeGenerator("  " + answer() + "\n")
        result = strong.generate_request(requests()[0], article(), Tokenizer(), generator, "run")
        audit = result["generation_metadata"]
        self.assertEqual(result["generated_text"], answer())
        self.assertEqual(audit["actual_output_tokens"], len(answer()))
        self.assertEqual(audit["generated_tokens"], len(answer()) + 4)
        self.assertGreater(audit["input_tokens"], audit["generated_tokens"])
        self.assertTrue(audit["raw_generated_text"].endswith("<eos>"))
        self.assertEqual(audit["finish_reason"], "eos")

    def test_maximum_length_model_missing_all_topics_is_kept_without_retry(self):
        for budget in (150, 250):
            row = requests()[0]; row["budget_tokens"] = budget
            generator = FakeGenerator(fill_cap=True)
            result = strong.generate_request(row, article(), Tokenizer(), generator, "run")
            self.assertEqual(len(generator.calls), 1)
            self.assertEqual(result["generated_text"], "x" * (budget - 3))
            self.assertEqual(result["topic_sections"], {})
            self.assertTrue(result["generation_metadata"]["incomplete_sentence"])
            self.assertEqual(result["generation_metadata"]["finish_reason"], "generation_cap")
            validate_inputs([result], [])

    def test_decode_expansion_and_overlong_model_outputs_fail_without_truncation(self):
        class ExpandingTokenizer(Tokenizer):
            def encode(self, text, add_special_tokens=False):
                return super().encode(text, add_special_tokens) + [1] * 1000

        generator = FakeGenerator()
        with self.assertRaisesRegex(ValueError, "r150_t0.*actual=.*budget=150"):
            strong.generate_request(requests()[0], article(), ExpandingTokenizer(), generator, "run")
        self.assertEqual(len(generator.calls), 1)
        generator = FakeGenerator("x" * 151)
        with self.assertRaisesRegex(ValueError, "r150_t0.*exceeds cap=147.*no truncation"):
            strong.generate_request(requests()[0], article(), Tokenizer(), generator, "run")
        self.assertEqual(generator.text, "x" * 151)

    def test_malformed_sections_get_zero_fact_coverage_with_unchanged_scorer(self):
        result = strong.generate_request(requests()[0], article(), Tokenizer(), FakeGenerator("No headings."), "run")
        facts = [{"fact_id": f"f{i}", "doc_id": "doc", "topic_id": f"t{i}", "claim": f"Fact {i}.",
                  "is_essential": True, "verification_status": "verified_by_team", "essentiality_status": "reviewed_by_team"}
                 for i in range(3)]
        classifier = Mock()
        classifier.predict.side_effect = lambda pairs: iter((0.99, 0.0) for _ in pairs)
        scored = evaluate([result], facts, Tokenizer(), classifier)
        self.assertEqual(scored["metrics"]["focus_coverage"], 0)
        self.assertEqual(scored["metrics"]["essential_coverage"], 0)
        self.assertIsNone(scored["metrics"]["focus_token_share"])
        self.assertEqual(scored["metrics"]["nli_pair_count"], 0)

    def test_input_loader_reads_no_facts_and_complete_pairs_preserve_split_order(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "dev"; root.mkdir()
            (root / "articles.jsonl").write_text(json.dumps(article()) + "\n")
            (root / "requests.jsonl").write_text("".join(json.dumps(r) + "\n" for r in requests()))
            (root / "facts.jsonl").mkdir()
            with patch.object(simple_baseline, "read_jsonl", wraps=simple_baseline.read_jsonl) as read:
                articles, rows = strong.load_inputs(directory, "dev")
            self.assertEqual([call.args[0].name for call in read.call_args_list], ["articles.jsonl", "requests.jsonl"])
            self.assertEqual(strong.select_pairs(rows, 1), requests()[:2])
            self.assertEqual(strong.select_pairs(rows, 2), requests())
            self.assertEqual(list(articles), ["doc"])

    def test_invalid_budget_and_ambiguous_source_labels_are_rejected(self):
        for budget in (0, 3, True, 2.5):
            with self.assertRaises(ValueError):
                strong.generation_cap(budget)
        source = article(); source["topics"][1]["label"] = source["topics"][0]["label"]
        with self.assertRaisesRegex(ValueError, "unique"):
            strong.build_messages(requests()[0], source)


class ResumeTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(); self.addCleanup(temporary.cleanup)
        self.output = Path(temporary.name) / "out.jsonl"
        self.rows, self.articles, self.tokenizer = requests()[:2], {"doc": article()}, Tokenizer()
        self.identity, self.fingerprint = {"method": strong.METHOD, "prompt_version": strong.PROMPT_VERSION}, "run"

    def prepare(self, resume=False):
        return strong.prepare_output(self.output, self.identity, self.fingerprint, self.rows, self.articles, self.tokenizer, resume)

    def record(self, index=0):
        return strong.generate_request(self.rows[index], article(), self.tokenizer, FakeGenerator(), self.fingerprint)

    def checkpoint(self):
        _, metadata, path = self.prepare()
        strong.write_metadata(path, metadata)
        strong.atomic_write(self.output, json.dumps(self.record()) + "\n")

    def test_resume_preserves_exact_records_and_refuses_overwrite_duplicates_or_foreign_ids(self):
        self.checkpoint()
        original = self.output.read_bytes()
        self.assertEqual(self.prepare(True)[0][0]["request_id"], self.rows[0]["request_id"])
        self.assertEqual(original, self.output.read_bytes())
        with self.assertRaisesRegex(ValueError, "already exists"):
            self.prepare()
        strong.atomic_write(self.output, original.decode() * 2)
        with self.assertRaisesRegex(ValueError, "duplicate"):
            self.prepare(True)
        record = self.record(1)
        strong.atomic_write(self.output, json.dumps(record) + "\n")
        with self.assertRaisesRegex(ValueError, "request-order prefix"):
            self.prepare(True)

    def test_resume_rejects_missing_or_changed_fingerprint_and_legacy_method(self):
        with self.assertRaisesRegex(ValueError, "without provenance"):
            self.prepare(True)
        self.checkpoint()
        original = self.identity
        for identity in ({"method": "equal-budget-strict"}, {**original, "prompt_version": "changed"},
                         {**original, "model_revision": "changed"}, {**original, "generation_cap": 300}):
            self.identity = identity
            with self.assertRaisesRegex(ValueError, "provenance mismatch"):
                self.prepare(True)
        self.identity, self.fingerprint = original, "changed"
        with self.assertRaisesRegex(ValueError, "provenance mismatch"):
            self.prepare(True)

    def test_resume_rejects_tampered_parser_raw_text_and_cap_counts(self):
        self.checkpoint()
        for mutate in (lambda r: r["parser_diagnostics"].update(missing_topic_ids=["t0"]),
                       lambda r: r["generation_metadata"].update(raw_generated_text="changed"),
                       lambda r: r["generation_metadata"].update(actual_output_tokens=1),
                       lambda r: r["generation_metadata"].update(generation_calls=2)):
            record = self.record(); mutate(record)
            strong.atomic_write(self.output, json.dumps(record) + "\n")
            with self.assertRaisesRegex(ValueError, "Resume"):
                self.prepare(True)

    def test_interrupted_run_resumes_without_extra_calls_for_saved_requests(self):
        generator = FakeGenerator()
        original = generator.generate_body

        def interrupt(messages, cap):
            if len(generator.calls) == 1:
                raise RuntimeError("interruption")
            return original(messages, cap)

        with patch.object(strong, "check_model_config", return_value=(Path("local"), {})), \
                patch("scripts.smoke_test_qwen3.environment_info", return_value={}), \
                patch.object(strong, "Generator", return_value=generator) as load:
            generator.generate_body = interrupt
            with self.assertRaisesRegex(RuntimeError, "interruption"):
                strong.run_generation(self.output, self.rows, self.articles, self.tokenizer, {}, self.identity, self.fingerprint)
            self.assertEqual(len(strong.read_jsonl(self.output)), 1)
            generator.generate_body = original
            strong.run_generation(self.output, self.rows, self.articles, self.tokenizer, {}, self.identity, self.fingerprint, True)
            self.assertEqual(len(generator.calls), 2)
            self.assertEqual(load.call_count, 2)
            strong.run_generation(self.output, self.rows, self.articles, self.tokenizer, {}, self.identity, self.fingerprint, True)
            self.assertEqual(load.call_count, 2)
        self.assertEqual([r["request_id"] for r in strong.read_jsonl(self.output)], [r["request_id"] for r in self.rows])

    def test_simple_baseline_output_tree_is_protected(self):
        for mode in ("qwen3_1_7b", "qwen3_1_7b_strict"):
            path = strong.PROJECT_ROOT / "outputs/simple_baseline" / mode / "new.jsonl"
            with self.assertRaisesRegex(ValueError, "protected"):
                strong.run_generation(path, self.rows, self.articles, self.tokenizer, {}, self.identity, self.fingerprint)

    def test_identity_tracks_pinned_model_prompt_parser_tokenizer_and_shared_code(self):
        config = {"model_id": simple_baseline.MODEL_ID, "revision": simple_baseline.MODEL_REVISION, "local_dir": "mock"}
        with patch.object(Path, "read_bytes", return_value=b"fixture"):
            identity, fingerprint = strong.run_identity(config, "dev", Path("data"), self.rows, self.output)
            with patch.object(strong, "PARSER_VERSION", "changed"):
                _, changed = strong.run_identity(config, "dev", Path("data"), self.rows, self.output)
        self.assertNotEqual(fingerprint, changed)
        self.assertEqual(identity["generation_calls_per_request"], 1)
        self.assertEqual(identity["model_revision"], simple_baseline.MODEL_REVISION)
        self.assertEqual(identity["token_margin"], 3)
        self.assertEqual(set(identity["input_sha256"]), {"articles.jsonl", "requests.jsonl"})
        self.assertEqual(len(identity["shared_code_sha256"]), 3)


if __name__ == "__main__":
    unittest.main()
