from contextlib import redirect_stdout
from copy import deepcopy
import hashlib
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from scripts import essential_metrics, score
from tests import test_scoring
from tests.test_scoring import FakeNLI, WordTokenizer, fact, prediction


def legacy_projection(actual, reference):
    
    if isinstance(reference, dict):
        return {key: legacy_projection(actual[key], value) for key, value in reference.items()}
    if isinstance(reference, list):
        return [legacy_projection(actual[i], value) for i, value in enumerate(reference)]
    return actual


def frozen_result(rows):
    result = score.compute_focus_swap_metrics(rows)
    result["requests"] = rows
    result["metrics"].update(essential_coverage=score.mean(
        score.coverage([d for d in row["fact_decisions"]
                        if d["topic_id"] != row["focus_topic_id"] and d["is_essential"]])
        for row in rows), eligible_requests={})
    return result


def pair_rows(pair_id="p150", budget=150, gain=1, topics=("a", "b", "c")):
    rows = test_scoring.FocusSwapTests().rows(pair_id, budget)
    for row in rows:
        row["required_topic_ids"] = list(topics)

        row["fact_decisions"] = [
            {"fact_id": topic + str(i), "topic_id": topic, "is_essential": essential,
             "status": "covered" if (gain == 0 or ((topic == row["focus_topic_id"]) == (gain > 0)))
             else "uncovered"}
            for topic in topics for i, essential in enumerate((True, True, False) if topic == "a"
                                                              else (True, False))
        ]
    return rows


class EssentialMetricsTests(unittest.TestCase):
    def evaluate(self, predictions, facts, probabilities=None):
        return score.evaluate(predictions, facts, WordTokenizer(), FakeNLI(probabilities))

    def test_focus_filters_essential_and_counts_only_covered_status(self):
        result = self.evaluate([prediction()], [fact("covered"), fact("contradicted"),
                              fact("uncovered"), fact("extra", essential=False)], {
                                  ("The rotor spins.", "covered"): (.9, .01),
                                  ("The rotor spins.", "contradicted"): (.01, .9),
                                  ("The rotor spins.", "extra"): (.9, .01)})
        row = result["requests"][0]
        self.assertEqual(row["focus_coverage"], .5)
        self.assertEqual(row["focus_essential_fact_count"], 3)
        self.assertEqual(row["focus_essential_coverage"], 1 / 3)
        self.assertEqual(row["per_topic_essential_fact_coverage"], {"a": 1 / 3, "b": None})

    def test_no_focus_essential_facts_is_null_and_excluded_from_macro(self):
        result = self.evaluate([prediction(), prediction("r2", focus="b")],
                               [fact("f"), fact("nonessential", "b", False)],
                               {("The rotor spins.", "f"): (.9, .01)})
        self.assertIsNone(result["requests"][1]["focus_essential_coverage"])
        self.assertEqual(result["requests"][1]["focus_essential_fact_count"], 0)
        self.assertEqual(result["metrics"]["focus_essential_coverage"], 1)
        self.assertEqual(result["metrics"]["eligible_requests"]["focus_essential_coverage"], 1)

        self.assertEqual(result["metrics"]["essential_coverage"], 1)
        self.assertEqual(result["metrics"]["essential_fas"], 1)
        self.assertTrue(result["metrics"]["essential_fas_defined"])

    def test_fas_uses_separate_macro_components_not_micro_or_request_fas(self):
        second = prediction("r2", focus="b", sections={"a": "A second answer.", "b": "B second answer."})
        facts = [fact("a1"), fact("a2"), fact("b1", "b"), fact("extra", essential=False)]
        probabilities = {("The rotor spins.", "a1"): (.9, .01),
                         ("The rotor spins.", "extra"): (.9, .01),
                         ("The stator stays still.", "b1"): (.9, .01),
                         ("A second answer.", "a1"): (.9, .01),
                         ("A second answer.", "a2"): (.9, .01)}
        metrics = self.evaluate([prediction(), second], facts, probabilities)["metrics"]
        self.assertEqual(metrics["focus_essential_coverage"], .25)
        self.assertEqual(metrics["essential_coverage"], 1)
        self.assertEqual(metrics["essential_fas"], .4)
        self.assertEqual(metrics["essential_fas_percent"], 40)
        self.assertEqual(metrics["fas"], .5)
        self.assertNotAlmostEqual(metrics["essential_fas"], 1 / 3)
        self.assertNotEqual(metrics["essential_fas"], .5)

    def test_zero_and_undefined_components(self):
        for facts, defined in (([], False), ([fact("a")], False),
                               ([fact("b", "b")], False), ([fact("a"), fact("b", "b")], True)):
            with self.subTest(facts=facts):
                result = self.evaluate([prediction()], facts)
                self.assertEqual(result["metrics"]["essential_fas"], 0.0)
                self.assertEqual(result["metrics"]["essential_fas_defined"], defined)
                self.assertEqual(any("essential_fas_defined=false" in w for w in result["warnings"]), not defined)
                json.dumps(result, allow_nan=False)

    def test_heading_only_missing_and_unverified_facts(self):
        pending = fact("pending")
        pending.update(verification_status="pending", essentiality_status="pending")
        nli = FakeNLI({("### A", "a"): (.99, 0)})
        result = score.evaluate([prediction(sections={"a": "### A"})],
                                [fact("a"), fact("b", "b"), pending], WordTokenizer(), nli, threshold=0)
        self.assertEqual(nli.seen, [])
        self.assertEqual(result["requests"][0]["per_topic_essential_fact_coverage"], {"a": 0, "b": 0})
        self.assertEqual(result["requests"][0]["focus_essential_fact_count"], 1)
        self.assertTrue(result["metrics"]["essential_fas_defined"])
        self.assertEqual(result["metrics"]["essential_fas"], 0)

    def test_signed_gain_and_identical_topic_denominators(self):
        for gain in (-1, 0, 1):
            with self.subTest(gain=gain):
                rows = pair_rows(gain=gain)
                result = score.add_essential_metrics(frozen_result(rows))
                self.assertEqual(result["metrics"][score.ESSENTIAL_GAIN], gain)
                self.assertEqual(result["metrics"]["essential_eligible_pair_count"], 1)
                terms = result["pairs"][0]["essential_fact_coverage_terms"]
                self.assertEqual(terms, {"a_in_a": float(gain >= 0), "a_in_b": float(gain <= 0),
                                         "b_in_a": float(gain <= 0), "b_in_b": float(gain >= 0)})
        rows = pair_rows()
        rows[0]["fact_decisions"][1]["status"] = "contradicted"
        result = score.add_essential_metrics(frozen_result(rows))
        self.assertEqual(result["pairs"][0]["essential_fact_coverage_terms"]["a_in_a"], .5)
        self.assertEqual(result["metrics"][score.ESSENTIAL_GAIN], .75)

    def test_inconsistent_gold_membership_rejected_not_silently_renormalized(self):
        rows = pair_rows()

        rows[1]["fact_decisions"][0]["fact_id"] = "different_gold_fact"
        with self.assertRaisesRegex(ValueError, "inconsistent verified essential facts"):
            score.add_essential_metrics(frozen_result(rows))

    def test_zero_essential_topic_skips_only_new_gain(self):
        for topic in ("a", "b"):
            rows = pair_rows()
            for row in rows:
                for decision in row["fact_decisions"]:
                    if decision["topic_id"] == topic:
                        decision["is_essential"] = False
            before = frozen_result(rows)
            after = score.add_essential_metrics(before)
            self.assertEqual(legacy_projection(after, before), before)
            self.assertEqual(after["metrics"]["eligible_pair_counts"][score.FACT_GAIN], 1)
            self.assertIsNone(after["metrics"][score.ESSENTIAL_GAIN])
            self.assertEqual(after["metrics"]["essential_eligible_pair_count"], 0)
            self.assertEqual(after["metrics"]["essential_pairs_skipped"], {"no_verified_essential_focus_facts": 1})

    def test_empty_answers_keep_defined_zero_gain_without_token_eligibility(self):
        rows = [prediction("a", sections={}), prediction("b", focus="b", sections={})]
        for row in rows:
            row["pair_id"] = "pair"
        result = self.evaluate(rows, [fact("a"), fact("b", "b")])
        self.assertIsNone(result["metrics"][score.TOKEN_GAIN])
        self.assertEqual(result["metrics"][score.ESSENTIAL_GAIN], 0)
        self.assertEqual(result["metrics"]["essential_eligible_pair_count"], 1)
        self.assertTrue(result["metrics"]["essential_fas_defined"])
        self.assertEqual(result["metrics"]["essential_fas"], 0)

    def test_structural_skips_unchanged(self):
        cases = [(pair_rows()[:1], "incomplete_pair"), (pair_rows() + [pair_rows()[0]], "more_than_two_records")]
        for key, value, reason in (("focus_topic_id", "a", "same_focus_topic"),
                                   ("doc_id", "other", "mismatched_doc_id"),
                                   ("budget_tokens", 250, "mismatched_budget_tokens"),
                                   ("required_topic_ids", ["c", "b", "a"], "mismatched_required_topic_ids")):
            rows = pair_rows()
            rows[1][key] = value
            cases.append((rows, reason))
        for rows, reason in cases:
            with self.subTest(reason=reason):
                before = frozen_result(rows)
                after = score.add_essential_metrics(before)
                self.assertEqual(legacy_projection(after, before), before)
                self.assertEqual(after["metrics"]["essential_pairs_skipped"], {reason: 1})
                self.assertIsNone(after["pairs"][0]["essential_fact_coverage_terms"])
                if reason == "mismatched_budget_tokens":
                    self.assertEqual(after["metrics"]["focus_swap_by_budget"], {})

    def test_pair_macro_budget_strata_and_shuffled_focus_positions(self):
        for topics in (("c", "b", "a"), ("d", "b", "c", "a"), ("e", "b", "d", "c", "a")):
            rows = (pair_rows("positive150", gain=1, topics=topics)
                    + pair_rows("negative250", 250, -1, topics)
                    + pair_rows("zero250", 250, 0, topics)
                    + pair_rows("partial150", topics=topics)[:1])
            missing = pair_rows("missing250", 250, topics=topics)
            for row in missing:
                for d in row["fact_decisions"]:
                    if d["topic_id"] == "b":
                        d["is_essential"] = False
            rows += missing
            result = score.add_essential_metrics(frozen_result(rows))
            shuffled = score.add_essential_metrics(frozen_result(list(reversed(rows))))
            self.assertEqual(result["pairs"], shuffled["pairs"])
            self.assertEqual(result["metrics"][score.ESSENTIAL_GAIN], 0)
            self.assertEqual(result["metrics"]["essential_eligible_pair_count"], 3)
            self.assertEqual(result["metrics"]["essential_pairs_skipped"],
                             {"incomplete_pair": 1, "no_verified_essential_focus_facts": 1})
            for budget, expected, count in (("150", 1, 1), ("250", -.5, 2)):
                group = result["metrics"]["focus_swap_by_budget"][budget]
                self.assertEqual(group[score.ESSENTIAL_GAIN], expected)
                self.assertEqual(group["essential_eligible_pair_count"], count)
                self.assertEqual(count + sum(group["essential_pairs_skipped"].values()), group["pair_group_count"])

    def test_empty_input_aggregation(self):
        result = score.add_essential_metrics(frozen_result([]))
        self.assertIsNone(result["metrics"]["focus_essential_coverage"])
        self.assertIsNone(result["metrics"][score.ESSENTIAL_GAIN])
        self.assertEqual(result["metrics"]["essential_eligible_pair_count"], 0)
        self.assertFalse(result["metrics"]["essential_fas_defined"])

    def test_full_legacy_projection_and_no_input_mutation(self):
        before = frozen_result(pair_rows())
        snapshot = deepcopy(before)
        after = score.add_essential_metrics(before)
        self.assertEqual(before, snapshot)
        self.assertEqual(legacy_projection(after, before), before)
        self.assertEqual(set(after["metrics"]) - set(before["metrics"]), {
            "focus_essential_coverage", score.ESSENTIAL_GAIN, "essential_fas",
            "essential_fas_percent", "essential_fas_defined",
            "essential_eligible_pair_count", "essential_pairs_skipped"})


class SavedScoreTests(unittest.TestCase):
    def test_all_historical_scores_and_saved_sidecars_preserve_every_old_json_path(self):
        processed = 0
        output_dir = score.PROJECT_ROOT / "outputs/evaluation/essential_metrics_extension"
        manifest = json.loads((output_dir / "manifest.json").read_text())
        self.assertEqual(len(manifest["processed"]), 11)
        self.assertEqual([(x["model_size"], x["method"], x["split"]) for x in manifest["unavailable"]],
                         [("1.7B", "C", "test")])
        for entry in manifest["processed"]:
            path = score.PROJECT_ROOT / entry["input_path"]
            data = path.read_bytes()
            original = json.loads(data)
            with self.subTest(path=path), patch.object(score, "NLIClassifier", side_effect=AssertionError("NLI called")), \
                    patch.object(score, "load_output_tokenizer", side_effect=AssertionError("tokenizer called")):
                result = score.add_essential_metrics(original)
                self.assertEqual(legacy_projection(result, original), original)
                self.assertEqual(path.read_bytes(), data)
                self.assertEqual(hashlib.sha256(data).hexdigest(), entry["input_sha256"])
                saved = json.loads((output_dir / entry["output_file"]).read_text())
                self.assertEqual(saved.pop("essential_metrics_extension")["input_sha256"], entry["input_sha256"])
                self.assertEqual(saved, result)

                gold = score.read_jsonl(score.PROJECT_ROOT / "dataset/V1/M1_Data_Submission" / entry["split"] / "facts.jsonl")
                for row in original["requests"]:
                    expected = {(f["fact_id"], f["topic_id"], f["is_essential"]) for f in gold
                                if f["verification_status"] == "verified_by_team" and f["doc_id"] == row["doc_id"]
                                and f["topic_id"] in row["required_topic_ids"]}
                    self.assertEqual({(d["fact_id"], d["topic_id"], d["is_essential"]) for d in row["fact_decisions"]}, expected)
                processed += 1
        self.assertEqual(processed, 11)

    def test_sidecar_refuses_overwrite_including_its_source(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "score.json"
            path.write_text(json.dumps(frozen_result(pair_rows())))
            before = path.read_bytes()
            with self.assertRaises(FileExistsError):
                essential_metrics.augment_saved_score(path, path, model_size="1.7B", method="S", split="dev")
            self.assertEqual(path.read_bytes(), before)

    def test_cli_runs_without_site_packages_or_model_libraries(self):
        with tempfile.TemporaryDirectory() as directory:
            command = [sys.executable, "-S", "-m", "scripts.essential_metrics", "--output-dir", directory]
            run = subprocess.run(command, cwd=score.PROJECT_ROOT, capture_output=True, text=True)
            self.assertEqual(run.returncode, 0, run.stderr)
            manifest = json.loads((Path(directory) / "manifest.json").read_text())
            self.assertEqual(len(manifest["processed"]), 11)
            for entry in manifest["processed"]:
                self.assertEqual(entry["new_inference_calls"], 0)
                if entry["split"] == "test":
                    self.assertIn("post-hoc analysis of frozen Test", entry["analysis"])
            again = subprocess.run(command, cwd=score.PROJECT_ROOT, capture_output=True, text=True)
            self.assertEqual(again.returncode, 2)
            self.assertIn("Refusing to overwrite", again.stderr)

    def test_cli_display_keeps_original_fas_first(self):
        result = score.evaluate([prediction()], [fact("a"), fact("b", "b")], WordTokenizer(), FakeNLI())
        result["run"] = {"nli": {"device": "mock"}}
        with redirect_stdout(io.StringIO()) as output:
            score.print_report(result)
        text = output.getvalue()
        self.assertEqual(text.splitlines()[0], "FocusAdapt Score: 0.0000")
        for name in ("focus_essential_coverage", score.ESSENTIAL_GAIN, "essential_fas"):
            self.assertIn(name + ":", text)


if __name__ == "__main__":
    unittest.main()
