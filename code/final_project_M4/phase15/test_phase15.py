import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
from m4.soft import SoftPrompt
from .selection import ORDER, choose, pair_weights, quality, pair_scores, inputs, OLD, read, checked
from .students import PairPrompt, cached_students


class FeedbackTests(unittest.TestCase):
    def test_signed_eg(self):
        self.assertAlmostEqual(quality(0, 0, -0.5, 0)["J"], -0.15)
        self.assertAlmostEqual(quality(0.25, 0.75, 0.5, 0.5)["EFAS"], 0.375)
        self.assertEqual(quality(1, 1, 1, 1)["J"], 1)
        with self.assertRaises(ValueError):
            quality(45, 0.2, 0, 1)

    def test_pair_means(self):
        _, train, _ = inputs()
        preds = checked(OLD / "teacher.jsonl", train)
        result = read(OLD / "teacher.scores.json")
        by_pair = pair_scores(preds, result)
        self.assertEqual(len(by_pair), 8)
        self.assertAlmostEqual(sum(v["EG"] for v in by_pair.values())/8, -0.11458333333333333)
        self.assertAlmostEqual(by_pair[train[0]["pair_id"]]["BEC"], (0.25 + 3/7)/2)
        result["pairs"][0]["request_ids"][0] = preds[0]["request_id"]
        with self.assertRaises(ValueError):
            pair_scores(preds, result)

    def test_pair_selection(self):
        pools = {name: {"x": {"J": 0}, "y": {"J": -0.2}} for name in ORDER}
        pools["strong_v1"]["y"]["J"] = -0.1
        self.assertEqual(choose(pools, ["x", "y"]), {"x": "simple", "y": "strong_v1"})

    def test_weights_survive_one_pair_batch(self):
        weights = pair_weights({"a": {"J": -0.1}, "b": {"J": 0.6}})
        self.assertAlmostEqual(sum(weights.values()), 2.0)
        self.assertTrue(0 < weights["a"] < weights["b"])
        obj = PairPrompt.__new__(PairPrompt)
        obj.pair_weights = {("r1", "r2"): weights["b"]}
        ce = torch.tensor([1., 2.], requires_grad=True)
        with patch.object(SoftPrompt, "losses", return_value=(ce, ce.mean())):
            _, loss = obj.losses(SimpleNamespace(ids=["r1", "r2"]))
        loss.backward()
        torch.testing.assert_close(ce.grad, torch.full((2,), weights["b"]/2))

    def test_originals(self):
        _, _, val = inputs()
        cached = cached_students(val)
        self.assertEqual(cached["E1"]["epoch"], 5)
        self.assertAlmostEqual(cached["E0"]["metrics"]["J"], 0.3343406593406593)
        self.assertAlmostEqual(cached["E1"]["metrics"]["J"], 0.24232954545454544)
