import copy
import unittest

from scripts.hardware_comparison import PROVENANCE_KEYS, compare_runs


class HardwareComparisonTests(unittest.TestCase):
    def setUp(self):
        self.rows = [dict(request_id=f"r{i}", pair_id="p", doc_id="d", budget_tokens=150,
                          required_topic_ids=["t0", "t1"], focus_topic_id=f"t{i}",
                          generation_metadata=dict(actual_output_tokens=20, generated_token_ids=[i]))
                     for i in range(2)]
        self.identity = dict.fromkeys(PROVENANCE_KEYS, "frozen")

    def compare(self, rows=None, identity=None, runtime="gpu0", **kwargs):
        return compare_runs(self.rows, rows if rows is not None else self.rows,
                            self.identity, identity if identity is not None else self.identity,
                            "gpu0", runtime, **kwargs)

    def test_cross_device_mismatch_warns_with_matched_control(self):
        rows = copy.deepcopy(self.rows)
        rows[0]["generation_metadata"]["generated_token_ids"] = [99]
        result = self.compare(rows, runtime="gpu1", historical=True, paired_same_device=True)
        self.assertEqual(result["exact_matches"], 1)
        self.assertTrue(result["warnings"])
        with self.assertRaisesRegex(ValueError, "same-device"):
            self.compare(rows, runtime="gpu1", historical=True)

    def test_unexpected_provenance_changes_are_fatal(self):
        for key in PROVENANCE_KEYS:
            identity = dict(self.identity, **{key: "changed"})
            with self.assertRaisesRegex(ValueError, "Provenance"):
                self.compare(identity=identity, runtime="gpu1", historical=True, paired_same_device=True)

    def test_missing_invalid_pairs_and_budget_are_fatal(self):
        for rows in ([], self.rows[:1], self.rows + self.rows):
            with self.assertRaises(ValueError):
                self.compare(rows)
        for key, value in (("focus_topic_id", "t0"), ("doc_id", "other"),
                           ("budget_tokens", 250), ("required_topic_ids", ["other"])):
            rows = copy.deepcopy(self.rows)
            rows[1][key] = value
            with self.assertRaises(ValueError):
                self.compare(rows)
        rows = copy.deepcopy(self.rows)
        rows[0]["generation_metadata"]["actual_output_tokens"] = 151
        with self.assertRaisesRegex(ValueError, "Budget"):
            self.compare(rows)

    def test_declared_prompt_change_and_repeat(self):
        self.assertEqual(self.compare()["exact_matches"], 2)
        self.compare(identity=dict(self.identity, prompt_sha256="new"), changed_keys=("prompt_sha256",))
        rows = copy.deepcopy(self.rows)
        rows[0]["generation_metadata"]["generated_token_ids"] = [9]
        self.assertTrue(self.compare(rows)["warnings"])

    def test_decoder_change_must_be_declared(self):
        candidate = dict(self.identity, experiment={"decoder": {"focus_period_margin": 0.0}})
        with self.assertRaisesRegex(ValueError, "undeclared decoder"):
            self.compare(identity=candidate)
        self.assertFalse(self.compare(identity=candidate, changed_keys=("decoder",))["warnings"])


if __name__ == "__main__":
    unittest.main()
