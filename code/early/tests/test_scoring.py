from contextlib import redirect_stdout, redirect_stderr
from copy import deepcopy
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from transformers import BatchEncoding

from scripts import score


class WordTokenizer:
    def encode(self, text, add_special_tokens=False):
        assert add_special_tokens is False
        return text.split()


class FakeNLI:
    def __init__(self, probabilities=None):
        self.probabilities = probabilities or {}
        self.seen = []

    def predict(self, pairs):
        for pair in pairs:
            self.seen.append(pair)
            yield self.probabilities.get(pair, (0.05, 0.05))


def prediction(request_id="r1", focus="a", sections=None, budget=100):
    if sections is None:
        sections = {"a": "### Focus\nThe rotor spins.", "b": "### Background\nThe stator stays still."}
    return {
        "request_id": request_id, "pair_id": request_id + "_pair", "doc_id": "d",
        "focus_topic_id": focus, "required_topic_ids": ["a", "b"], "budget_tokens": budget,
        "generated_text": "\n\n".join(sections.values()), "topic_sections": sections,
    }


def fact(fact_id, topic="a", essential=True, claim=None, doc="d"):
    return {
        "fact_id": fact_id, "doc_id": doc, "topic_id": topic, "claim": claim or fact_id,
        "is_essential": essential, "verification_status": "verified_by_team",
        "essentiality_status": "reviewed_by_team",
    }


class ScoringTests(unittest.TestCase):
    def evaluate(self, predictions, facts, probabilities=None, threshold=0.5):
        return score.evaluate(predictions, facts, WordTokenizer(), FakeNLI(probabilities), threshold)

    def test_paraphrase_is_covered_and_premise_direction_is_correct(self):
        claim = "The rotor is a moving component."
        nli = FakeNLI({("The rotor spins.", claim): (0.9, 0.03)})
        result = score.evaluate([prediction()], [fact("f", claim=claim)], WordTokenizer(), nli)
        self.assertEqual(result["metrics"]["focus_coverage"], 1)
        self.assertEqual(nli.seen, [("The rotor spins.", claim)])
        self.assertEqual(result["requests"][0]["fact_decisions"][0]["status"], "covered")

    def test_contradicted_and_neutral_are_not_covered(self):
        probabilities = {("The rotor spins.", "contradicted"): (0.1, 0.85)}
        result = self.evaluate([prediction()], [fact("contradicted"), fact("neutral")], probabilities)
        self.assertEqual(result["metrics"]["focus_coverage"], 0)
        self.assertEqual(result["metrics"]["fact_status_counts"], {"covered": 0, "contradicted": 1, "uncovered": 1})

    def test_maxima_across_sentences_and_contradiction_wins_tie(self):
        p = prediction(sections={"a": "### A\nIt moves. It stays still.", "b": ""})
        probabilities = {("It moves.", "f"): (0.8, 0.1), ("It stays still.", "f"): (0.1, 0.8)}
        decision = self.evaluate([p], [fact("f")], probabilities)["requests"][0]["fact_decisions"][0]
        self.assertEqual(decision["status"], "contradicted")
        self.assertEqual(decision["max_entailment"], 0.8)
        self.assertEqual(decision["max_contradiction"], 0.8)
        self.assertEqual(decision["entailment_premise"], "It moves.")
        self.assertEqual(decision["contradiction_premise"], "It stays still.")

    def test_threshold_is_inclusive_and_configurable(self):
        self.assertEqual(score.fact_status(0.5, 0.4, 0.5), "covered")
        self.assertEqual(score.fact_status(0.5, 0.4, 0.6), "uncovered")
        self.assertEqual(score.fact_status(0.5, 0.5, 0.5), "contradicted")
        for threshold in (-0.1, 1.1, float("nan"), float("inf")):
            with self.subTest(threshold=threshold), self.assertRaisesRegex(ValueError, "threshold"):
                self.evaluate([prediction()], [], threshold=threshold)

    def test_focus_and_essential_sets_exclude_nonessential_background(self):
        facts = [fact("f1", essential=False), fact("f2", "b"), fact("f3", "b", False),
                 fact("f4", "c"), fact("f5", "other_topic", doc="other")]
        probabilities = {("The rotor spins.", "f1"): (0.9, 0.05), ("The stator stays still.", "f2"): (0.9, 0.05)}
        result = self.evaluate([prediction()], facts, probabilities)
        metrics = result["metrics"]
        self.assertEqual(metrics["focus_coverage"], 1)
        self.assertEqual(metrics["essential_coverage"], 1)
        self.assertAlmostEqual(metrics["overall_coverage"], 2 / 3)
        self.assertEqual(result["requests"][0]["essential_fact_count"], 1)
        self.assertEqual(result["annotations"]["skipped_outside_predictions"], 2)

    def test_macro_average_and_harmonic_mean_not_micro_or_mean_of_fas(self):
        facts = [fact("f1"), fact("f2"), fact("f3", "b")]
        first = prediction()
        second = prediction("r2", focus="b", sections={"a": "### A\nA second answer.", "b": "### B\nB second answer."})
        probabilities = {
            ("The rotor spins.", "f1"): (0.9, 0.01),
            ("The stator stays still.", "f3"): (0.9, 0.01),
            ("A second answer.", "f1"): (0.9, 0.01),
            ("A second answer.", "f2"): (0.9, 0.01),
        }
        result = self.evaluate([first, second], facts, probabilities)
        metrics = result["metrics"]
        self.assertEqual(metrics["focus_coverage"], 0.25)
        self.assertEqual(metrics["essential_coverage"], 1)
        self.assertAlmostEqual(metrics["fas"], 0.4)
        self.assertEqual(metrics["fas_percent"], 40)
        self.assertEqual(metrics["unique_verified_facts"], 3)
        self.assertEqual(metrics["request_fact_evaluations"], 6)

    def test_missing_section_is_reported_and_never_borrows_other_topic(self):
        p = prediction(sections={"a": "### A\nThe stator stays still."})
        result = self.evaluate([p], [fact("f", "b")], {("The stator stays still.", "f"): (0.9, 0.01)}, threshold=0)
        self.assertEqual(result["requests"][0]["missing_topic_sections"], ["b"])
        self.assertEqual(result["metrics"]["essential_coverage"], 0)
        self.assertEqual(result["metrics"]["fact_status_counts"]["uncovered"], 1)
        self.assertEqual(result["metrics"]["requests_with_missing_sections"], 1)
        self.assertTrue(any("missing topic sections: b" in warning for warning in result["warnings"]))
        self.assertEqual(result["requests"][0]["topic_token_shares"]["b"], 0)

    def test_headings_in_full_count_independent_of_section_counts(self):
        p = prediction(budget=13)
        p["generated_text"] = "Intro text.\n" + p["generated_text"] + "\nClosing text."
        result = self.evaluate([p], [])
        row = result["requests"][0]
        self.assertEqual(row["section_token_counts"], {"a": 5, "b": 6})
        self.assertEqual(row["output_tokens"], 15)
        self.assertEqual(row["section_token_total"], 11)
        self.assertAlmostEqual(row["focus_token_share"], 5 / 11)
        self.assertAlmostEqual(sum(row["topic_token_shares"].values()), 1)
        self.assertAlmostEqual(row["budget_utilization"], 15 / 13)
        self.assertEqual(result["metrics"]["budget_violation_rate"], 1)

    def test_budget_equality_is_allowed_and_utilization_is_macro_averaged(self):
        first, second = prediction(budget=11), prediction("r2", budget=5)
        result = self.evaluate([first, second], [])
        self.assertEqual(result["metrics"]["budget_violation_rate"], 0.5)
        self.assertEqual(result["metrics"]["mean_budget_utilization"], 1.6)
        self.assertEqual(result["metrics"]["mean_output_tokens"], 11)

    def test_empty_denominators_and_zero_section_tokens_are_explicit(self):
        result = self.evaluate([prediction(sections={"a": "", "b": ""})], [])
        self.assertEqual(result["metrics"]["fas"], 0)
        self.assertFalse(result["metrics"]["fas_defined"])
        self.assertIsNone(result["metrics"]["focus_coverage"])
        self.assertIsNone(result["metrics"]["essential_coverage"])
        self.assertIsNone(result["metrics"]["focus_token_share"])
        self.assertEqual(result["metrics"]["eligible_requests"]["focus_coverage"], 0)
        self.assertTrue(result["warnings"])
        json.dumps(result, allow_nan=False)

    def test_ineligible_requests_are_excluded_from_macro_component(self):
        second = prediction("r2", focus="b")
        result = self.evaluate([prediction(), second], [fact("f")], {("The rotor spins.", "f"): (0.9, 0.01)})
        self.assertEqual(result["metrics"]["eligible_requests"]["focus_coverage"], 1)
        self.assertEqual(result["metrics"]["eligible_requests"]["essential_coverage"], 1)
        self.assertEqual(result["metrics"]["fas"], 1)

    def test_annotation_filter_counts(self):
        pending = fact("pending")
        pending.update(verification_status="pending", essentiality_status="pending")
        result = self.evaluate([prediction()], [fact("f"), pending, fact("other", "c")])
        self.assertEqual(result["annotations"], {
            "loaded": 3, "verified": 2, "included": 1, "skipped": 2,
            "skipped_unverified": 1, "skipped_outside_predictions": 1,
        })

    def test_segmentation_removes_headings_and_bullet_markers(self):
        section = "### Heading\n- First sentence. Second sentence!\n2. Another unit\n**Background**\nTitle\n-----\nLast unit"
        self.assertEqual(score.split_units(section), ["First sentence.", "Second sentence!", "Another unit", "Last unit"])

    def test_duplicate_request_ids(self):
        with self.assertRaisesRegex(ValueError, "duplicate request_id"):
            self.evaluate([prediction(), prediction()], [])

    def test_invalid_prediction_fields(self):
        changes = [
            ("request_id", "", "request_id"), ("pair_id", None, "pair_id"),
            ("focus_topic_id", "c", "focus_topic_id"), ("budget_tokens", True, "positive integer"),
            ("budget_tokens", 0, "positive integer"), ("budget_tokens", 1.5, "positive integer"),
            ("required_topic_ids", ["a", "a"], "unique strings"),
            ("required_topic_ids", ["a", {}], "unique strings"),
            ("generated_text", None, "generated_text"), ("topic_sections", [], "topic_sections"),
            ("topic_sections", {"a": 4}, "topic_sections"),
            ("topic_sections", {"c": "text"}, "outside required_topic_ids"),
            ("topic_sections", {"a": "Invented section absent from answer."}, "verbatim"),
        ]
        for field, value, message in changes:
            with self.subTest(field=field, value=value):
                p = prediction()
                p[field] = value
                with self.assertRaisesRegex(ValueError, message):
                    self.evaluate([p], [])

    def test_overlapping_sections_and_inconsistent_pairs_are_rejected(self):
        p = prediction(sections={"a": "Same sentence.", "b": "Same sentence."})
        p["generated_text"] = "Same sentence."
        with self.assertRaisesRegex(ValueError, "without overlap"):
            self.evaluate([p], [])
        p = prediction("r2", budget=5)
        p["pair_id"] = prediction()["pair_id"]
        with self.assertRaisesRegex(ValueError, "within pair_id"):
            self.evaluate([prediction(), p], [])

    def test_invalid_fact_fields_and_topic_doc_consistency(self):
        for field, value, message in [("claim", "", "claim"), ("is_essential", "true", "boolean"),
                                      ("essentiality_status", "pending", "reviewed_by_team"),
                                      ("doc_id", "wrong", "inconsistent doc_id")]:
            with self.subTest(field=field):
                f = fact("f")
                f[field] = value
                with self.assertRaisesRegex(ValueError, message):
                    self.evaluate([prediction()], [f])
        with self.assertRaisesRegex(ValueError, "duplicate fact_id"):
            self.evaluate([prediction()], [fact("f"), fact("f")])

    def test_jsonl_errors_include_file_line_and_reject_duplicate_keys(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "bad.jsonl"
            for contents, message in [("{}\nnot json\n", "bad.jsonl:2"), ("[]\n", "JSON object"),
                                      ('{"x":1,"x":2}\n', "duplicate JSON key")]:
                with self.subTest(contents=contents):
                    path.write_text(contents)
                    with self.assertRaisesRegex(ValueError, message):
                        score.read_jsonl(path)
        with self.assertRaisesRegex(ValueError, "at least one request"):
            self.evaluate([], [])

    def test_fixture_matches_schema_and_contains_only_demo_ids(self):
        root = Path(__file__).parent / "fixtures"
        predictions = score.read_jsonl(root / "sample_predictions.jsonl")
        facts = score.read_jsonl(root / "sample_facts.jsonl")
        result = self.evaluate(predictions, facts)
        self.assertEqual(result["annotations"]["included"], 5)
        self.assertTrue(all(p["request_id"].startswith("demo_") for p in predictions))


class ModelAdapterTests(unittest.TestCase):
    def test_label_mapping_uses_names_and_rejects_generic_labels(self):
        self.assertEqual(score.label_indices({0: "neutral", 1: "CONTRADICTION", 2: "entailment"})["entailment"], 2)
        with self.assertRaisesRegex(ValueError, "id2label"):
            score.label_indices({0: "LABEL_0", 1: "LABEL_1", 2: "LABEL_2"})

    def make_classifier(self, batch_size=2):
        model = torch.nn.Linear(1, 1)
        model.config = SimpleNamespace(id2label={0: "neutral", 1: "contradiction", 2: "entailment"}, max_position_embeddings=512)

        def forward(input_ids):
            self.assertTrue(torch.is_inference_mode_enabled())
            self.assertFalse(model.training)
            return SimpleNamespace(logits=torch.tensor([[0.0, 1.0, 3.0]]).repeat(input_ids.shape[0], 1))

        model.forward = forward
        load_model = self.enterContext(patch("transformers.AutoModelForSequenceClassification.from_pretrained", return_value=model))
        load_tokenizer = self.enterContext(patch("transformers.AutoTokenizer.from_pretrained"))
        load_tokenizer.return_value.side_effect = lambda premises, claims, **kwargs: BatchEncoding({"input_ids": torch.ones((len(premises), 8), dtype=torch.long)})
        self.enterContext(patch("torch.cuda.is_available", return_value=False))
        classifier = score.NLIClassifier("example/nli", "a" * 40, "auto", batch_size, 512, Path("unused"), True)
        for loader in (load_model, load_tokenizer):
            self.assertFalse(loader.call_args.kwargs["trust_remote_code"])
            self.assertEqual(loader.call_args.kwargs["revision"], "a" * 40)
            self.assertTrue(loader.call_args.kwargs["local_files_only"])
        return classifier, load_tokenizer.return_value

    def test_batched_softmax_eval_inference_and_cpu_selection(self):
        classifier, tokenizer = self.make_classifier()
        pairs = [("premise", "hypothesis")] * 5
        scores = list(classifier.predict(pairs))
        expected = torch.tensor([0.0, 1.0, 3.0]).softmax(0)
        self.assertEqual(len(scores), 5)
        self.assertAlmostEqual(scores[0][0], expected[2].item())
        self.assertAlmostEqual(scores[0][1], expected[1].item())
        self.assertEqual(tokenizer.call_count, 3)
        self.assertEqual(classifier.pair_count, 5)
        self.assertEqual(classifier.metadata["device"], "cpu")
        self.assertEqual(tokenizer.call_args.args[0], ["premise"])
        self.assertEqual(tokenizer.call_args.args[1], ["hypothesis"])

    def test_long_pairs_fail_instead_of_silent_truncation(self):
        classifier, tokenizer = self.make_classifier()
        tokenizer.side_effect = None
        tokenizer.return_value = BatchEncoding({"input_ids": torch.ones((1, 513), dtype=torch.long)})
        with self.assertRaisesRegex(ValueError, "no text was silently truncated"):
            list(classifier.predict([("premise", "claim")]))

    def test_tokenizer_load_is_local_and_records_actual_override_provenance(self):
        config = {"local_dir": "models/Qwen3-1.7B", "model_id": "Qwen/Qwen3-1.7B", "revision": "a" * 40}
        with tempfile.TemporaryDirectory() as directory:
            with patch("transformers.AutoTokenizer.from_pretrained") as loader:
                _, metadata = score.load_output_tokenizer(directory, config)
                self.assertTrue(loader.call_args.kwargs["local_files_only"])
                self.assertFalse(loader.call_args.kwargs["trust_remote_code"])
                self.assertIsNone(metadata["revision"])
                self.assertEqual(metadata["configured_revision"], "a" * 40)


class FocusSwapTests(unittest.TestCase):
    def rows(self, pair_id="p150", budget=150):

        return [
            {"request_id": pair_id + "_a", "pair_id": pair_id, "doc_id": "d",
             "budget_tokens": budget, "required_topic_ids": ["a", "b"], "focus_topic_id": "a",
             "topic_token_shares": {"a": 0.7, "b": 0.3}, "per_topic_fact_coverage": {"a": 0.8, "b": 0.3}},
            {"request_id": pair_id + "_b", "pair_id": pair_id, "doc_id": "d",
             "budget_tokens": budget, "required_topic_ids": ["a", "b"], "focus_topic_id": "b",
             "topic_token_shares": {"a": 0.3, "b": 0.7}, "per_topic_fact_coverage": {"a": 0.4, "b": 0.9}},
        ]

    def test_hand_calculated_positive_gains_and_four_terms(self):
        result = score.compute_focus_swap_metrics(self.rows())
        self.assertAlmostEqual(result["metrics"][score.TOKEN_GAIN], 0.4)
        self.assertAlmostEqual(result["metrics"][score.FACT_GAIN], 0.5)
        self.assertEqual(result["metrics"]["eligible_pair_counts"], {score.TOKEN_GAIN: 1, score.FACT_GAIN: 1})
        self.assertEqual(result["pairs"][0]["token_share_terms"],
                         {"a_in_a": 0.7, "a_in_b": 0.3, "b_in_a": 0.3, "b_in_b": 0.7})
        self.assertEqual(result["pairs"][0]["fact_coverage_terms"],
                         {"a_in_a": 0.8, "a_in_b": 0.4, "b_in_a": 0.3, "b_in_b": 0.9})
        self.assertEqual(result["warnings"], [])

    def test_negative_gains_are_not_clipped_or_shifted(self):
        rows = self.rows()
        rows[0]["topic_token_shares"], rows[1]["topic_token_shares"] = {"a": 0.3, "b": 0.7}, {"a": 0.7, "b": 0.3}
        for row in rows:
            row["per_topic_fact_coverage"] = row["topic_token_shares"].copy()
        result = score.compute_focus_swap_metrics(rows)
        for metric in (score.TOKEN_GAIN, score.FACT_GAIN):
            self.assertAlmostEqual(result["metrics"][metric], -0.4)
            self.assertAlmostEqual(result["pairs"][0][metric], -0.4)

    def test_identical_outputs_have_zero_gains(self):
        rows = self.rows()
        for field in ("topic_token_shares", "per_topic_fact_coverage"):
            rows[1][field] = rows[0][field].copy()
        result = score.compute_focus_swap_metrics(rows)
        self.assertEqual(result["metrics"][score.TOKEN_GAIN], 0)
        self.assertEqual(result["metrics"][score.FACT_GAIN], 0)

    def test_row_reordering_and_topic_position_do_not_change_gains(self):
        rows = self.rows() + self.rows("p250", 250)
        for row in rows:
            row["required_topic_ids"] = ["background", "b", "a"]
            row["topic_token_shares"] = {topic: share / 2 for topic, share in row["topic_token_shares"].items()}
            row["topic_token_shares"]["background"] = 0.5
            row["per_topic_fact_coverage"]["background"] = 1
        before = deepcopy(rows)
        result = score.compute_focus_swap_metrics(rows)
        self.assertEqual(result, score.compute_focus_swap_metrics(list(reversed(rows))))
        self.assertEqual(rows, before)
        self.assertAlmostEqual(result["metrics"][score.TOKEN_GAIN], 0.2)
        self.assertEqual(result["pairs"][0]["topic_a"], "a")
        self.assertEqual(result["pairs"][0]["topic_b"], "b")

    def test_budget_strata_and_overall_mean_weight_pairs_equally(self):
        positive = self.rows()
        negative = self.rows("negative150")
        for row in negative:
            row["focus_topic_id"] = "b" if row["focus_topic_id"] == "a" else "a"
            row["per_topic_fact_coverage"] = row["topic_token_shares"].copy()
        zero = self.rows("zero250", 250)
        for field in ("topic_token_shares", "per_topic_fact_coverage"):
            zero[1][field] = zero[0][field].copy()
        maximum = self.rows("maximum40", 40)
        for row in maximum:
            values = {topic: float(topic == row["focus_topic_id"]) for topic in ("a", "b")}
            row.update(topic_token_shares=values, per_topic_fact_coverage=values)
        rows = positive + negative + zero + maximum + self.rows("partial150")[:1]
        metrics = score.compute_focus_swap_metrics(rows)["metrics"]
        self.assertAlmostEqual(metrics[score.TOKEN_GAIN], 0.25)
        self.assertAlmostEqual(metrics[score.FACT_GAIN], 0.275)
        self.assertEqual(metrics["pair_group_count"], 5)
        self.assertEqual(metrics["eligible_pair_counts"], {score.TOKEN_GAIN: 4, score.FACT_GAIN: 4})
        groups = metrics["focus_swap_by_budget"]
        self.assertEqual(list(groups), ["40", "150", "250"])
        self.assertAlmostEqual(groups["150"][score.TOKEN_GAIN], 0)
        self.assertAlmostEqual(groups["150"][score.FACT_GAIN], 0.05)
        self.assertEqual(groups["250"][score.TOKEN_GAIN], 0)
        self.assertEqual(groups["40"][score.TOKEN_GAIN], 1)
        for summary in (metrics, *groups.values()):
            for metric in (score.TOKEN_GAIN, score.FACT_GAIN):
                self.assertEqual(summary["eligible_pair_counts"][metric]
                                 + sum(summary["pairs_skipped"][metric].values()), summary["pair_group_count"])

    def test_full_signed_range_including_negative_one(self):
        for expected in (-1, 1):
            rows = self.rows()
            for row in rows:
                values = {topic: float((topic == row["focus_topic_id"]) == (expected == 1)) for topic in ("a", "b")}
                row.update(topic_token_shares=values, per_topic_fact_coverage=values)
            metrics = score.compute_focus_swap_metrics(rows)["metrics"]
            self.assertEqual(metrics[score.TOKEN_GAIN], expected)
            self.assertEqual(metrics[score.FACT_GAIN], expected)

    def test_invalid_groups_report_skips_instead_of_selecting_two_rows(self):
        cases = []
        cases.append((self.rows()[:1], "incomplete_pair"))
        rows = self.rows()
        rows[1]["focus_topic_id"] = "a"
        cases.append((rows, "same_focus_topic"))
        rows = self.rows()
        extra = deepcopy(rows[0])
        extra["request_id"] = "extra"
        cases.append((rows + [extra], "more_than_two_records"))
        for key, value in (("doc_id", "other"), ("budget_tokens", 250), ("required_topic_ids", ["b", "a"])):
            rows = self.rows()
            rows[1][key] = value
            cases.append((rows, "mismatched_" + key))
        for rows, reason in cases:
            with self.subTest(reason=reason):
                result = score.compute_focus_swap_metrics(rows)
                for metric in (score.TOKEN_GAIN, score.FACT_GAIN):
                    self.assertIsNone(result["metrics"][metric])
                    self.assertEqual(result["metrics"]["eligible_pair_counts"][metric], 0)
                    self.assertEqual(result["metrics"]["pairs_skipped"][metric], {reason: 1})
                self.assertTrue(any(reason in warning for warning in result["warnings"]))
                if reason == "mismatched_budget_tokens":
                    self.assertIsNone(result["pairs"][0]["budget_tokens"])
                    self.assertEqual(result["metrics"]["focus_swap_by_budget"], {})
                    self.assertEqual(result["metrics"]["pairs_without_budget_stratum"], 1)

    def test_token_and_fact_pair_eligibility_are_independent(self):
        rows = self.rows()
        rows[0]["topic_token_shares"] = {"a": None, "b": None}
        result = score.compute_focus_swap_metrics(rows)
        self.assertIsNone(result["metrics"][score.TOKEN_GAIN])
        self.assertAlmostEqual(result["metrics"][score.FACT_GAIN], 0.5)
        self.assertEqual(result["metrics"]["pairs_skipped"][score.TOKEN_GAIN], {"no_section_tokens": 1})
        for topic in ("a", "b"):
            rows = self.rows()
            for row in rows:
                row["per_topic_fact_coverage"][topic] = None
            result = score.compute_focus_swap_metrics(rows)
            self.assertAlmostEqual(result["metrics"][score.TOKEN_GAIN], 0.4)
            self.assertIsNone(result["metrics"][score.FACT_GAIN])
            self.assertEqual(result["metrics"]["pairs_skipped"][score.FACT_GAIN], {"no_verified_focus_facts": 1})

    def test_no_pair_groups_has_null_scores_and_zero_counts(self):
        result = score.compute_focus_swap_metrics([])
        self.assertIsNone(result["metrics"][score.TOKEN_GAIN])
        self.assertIsNone(result["metrics"][score.FACT_GAIN])
        self.assertEqual(result["metrics"]["pair_group_count"], 0)
        self.assertEqual(result["pairs"], [])
        json.dumps(result, allow_nan=False)

    def test_partial_prediction_keeps_defined_fas(self):
        facts = [fact("f1"), fact("f2", "b")]
        nli = FakeNLI({("The rotor spins.", "f1"): (0.9, 0.01), ("The stator stays still.", "f2"): (0.9, 0.01)})
        result = score.evaluate([prediction()], facts, WordTokenizer(), nli)
        self.assertEqual(result["metrics"]["fas"], 1)
        self.assertTrue(result["metrics"]["fas_defined"])
        for metric in (score.TOKEN_GAIN, score.FACT_GAIN):
            self.assertIsNone(result["metrics"][metric])
            self.assertEqual(result["metrics"]["pairs_skipped"][metric], {"incomplete_pair": 1})
        self.assertTrue(any("incomplete_pair" in warning for warning in result["warnings"]))

    def test_three_and_five_topic_normalization_uses_every_section(self):
        for extras in (("c",), ("c", "d", "e")):
            sections_a = {"b": "b " * 3, **{t: t + " " for t in extras}, "a": "a " * 7}
            sections_b = {"b": "b " * 7, **{t: t + " " for t in extras}, "a": "a " * 3}
            rows = [prediction("a", "a", sections_a), prediction("b", "b", sections_b)]
            for row in rows:
                row.update(pair_id="pair", required_topic_ids=list(sections_a))
            result = score.evaluate(rows, [], WordTokenizer(), FakeNLI())
            self.assertAlmostEqual(result["metrics"][score.TOKEN_GAIN], 4 / (10 + len(extras)))
            self.assertIsNone(result["metrics"][score.FACT_GAIN])
            self.assertEqual(result["requests"][0]["per_topic_fact_coverage"], {t: None for t in sections_a})

    def test_missing_and_blank_sections_give_zero_not_false_coverage(self):
        class CharacterTokenizer:
            def encode(self, text, **kwargs):
                return list(text)

        for missing in (True, False):
            sections = {"b": "The stator stays still."}
            if not missing:
                sections["a"] = " \n  "
            rows = [prediction("r1", sections=sections), prediction("r2", focus="b")]
            for row in rows:
                row["pair_id"] = "pair"
            nli = FakeNLI({("The rotor spins.", "f1"): (0.9, 0.01), ("The stator stays still.", "f2"): (0.9, 0.01)})
            result = score.evaluate(rows, [fact("f1"), fact("f2", "b")], CharacterTokenizer(), nli)
            self.assertEqual(result["requests"][0]["section_token_counts"]["a"], 0)
            self.assertEqual(result["requests"][0]["per_topic_fact_coverage"]["a"], 0)
            self.assertAlmostEqual(result["metrics"][score.FACT_GAIN], -0.5)
            self.assertLess(result["metrics"][score.TOKEN_GAIN], 0)

    def test_all_zero_section_tokens_skip_token_gain_but_keep_zero_fact_gain(self):
        rows = [prediction("r1", sections={}), prediction("r2", focus="b", sections={})]
        for row in rows:
            row["pair_id"] = "pair"
        result = score.evaluate(rows, [fact("f1"), fact("f2", "b")], WordTokenizer(), FakeNLI())
        self.assertIsNone(result["metrics"][score.TOKEN_GAIN])
        self.assertEqual(result["metrics"][score.FACT_GAIN], 0)
        self.assertEqual(result["metrics"]["eligible_pair_counts"], {score.TOKEN_GAIN: 0, score.FACT_GAIN: 1})
        self.assertEqual(result["metrics"]["fas"], 0)
        self.assertTrue(result["metrics"]["fas_defined"])

    def test_same_focus_and_overfull_inputs_keep_single_request_metrics(self):
        for count in (2, 3):
            rows = [prediction(f"r{i}") for i in range(count)]
            for row in rows:
                row["pair_id"] = "pair"
            result = score.evaluate(rows, [fact("f")], WordTokenizer(), FakeNLI())
            self.assertEqual(result["metrics"]["evaluated_requests"], count)
            self.assertIsNone(result["metrics"][score.TOKEN_GAIN])
            self.assertIsNone(result["metrics"][score.FACT_GAIN])
            self.assertEqual(result["metrics"]["focus_coverage"], 0)
            self.assertTrue(result["warnings"])

    def test_swap_fixture_reuses_nli_decisions_and_preserves_original_fas(self):
        root = Path(__file__).parent / "fixtures"
        predictions = score.read_jsonl(root / "swap_predictions.jsonl")
        facts = score.read_jsonl(root / "swap_facts.jsonl")
        nli = FakeNLI({(f["claim"], f["claim"]): (0.99, 0.001) for f in facts})
        result = score.evaluate(predictions, facts, WordTokenizer(), nli)
        self.assertEqual(len(nli.seen), 38)
        self.assertEqual(result["metrics"]["nli_pair_count"], 38)
        by_budget = result["metrics"]["focus_swap_by_budget"]
        self.assertEqual(by_budget["150"][score.FACT_GAIN], 0.5)
        self.assertEqual(by_budget["250"][score.FACT_GAIN], -0.5)
        self.assertEqual(by_budget["40"][score.FACT_GAIN], 0)
        self.assertGreater(by_budget["150"][score.TOKEN_GAIN], 0)
        self.assertLess(by_budget["250"][score.TOKEN_GAIN], 0)
        self.assertEqual(by_budget["40"][score.TOKEN_GAIN], 0)

        self.assertAlmostEqual(result["metrics"]["focus_coverage"], 2 / 3)
        self.assertEqual(result["metrics"]["essential_coverage"], 1)
        self.assertEqual(result["metrics"]["fas"], 0.8)


class CLITests(unittest.TestCase):
    def test_cli_first_stdout_line_and_json_agree(self):
        fixtures = Path(__file__).parent / "fixtures"
        classifier = FakeNLI()
        classifier.metadata = {"device": "mock-cpu"}
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "score.json"
            args = ["score.py", "--predictions", str(fixtures / "sample_predictions.jsonl"),
                    "--gold-facts", str(fixtures / "sample_facts.jsonl"), "--output-json", str(output)]
            with patch("sys.argv", args), patch.object(score, "load_output_tokenizer", return_value=(WordTokenizer(), {})), \
                    patch.object(score, "NLIClassifier", return_value=classifier), redirect_stdout(io.StringIO()) as stdout:
                score.main()
            result = json.loads(output.read_text())
            self.assertEqual(stdout.getvalue().splitlines()[0], f"FocusAdapt Score: {result['metrics']['fas']:.4f}")

    def test_invalid_cli_threshold_fails_before_model_loading(self):
        args = ["score.py", "--predictions", "unused", "--gold-facts", "unused", "--threshold", "nan"]
        with patch("sys.argv", args), patch.object(score, "NLIClassifier") as model, \
                redirect_stderr(io.StringIO()) as stderr, self.assertRaises(SystemExit) as error:
            score.main()
        self.assertEqual(error.exception.code, 2)
        self.assertIn("threshold must be finite", stderr.getvalue())
        model.assert_not_called()


if __name__ == "__main__":
    unittest.main()
