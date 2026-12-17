from contextlib import redirect_stdout
from io import StringIO
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

from scripts.score_m3_batched import BatchedJudge, batched_evaluate, key_for
from src.score import evaluate
from test_score_v2 import inputs, Judge, NLI, Tokenizer


class BatchScoreTests(unittest.TestCase):
    def test_collected_calls_preserve_all_ten_metrics_and_cross_focus_queries(self):
        predictions, facts, articles = inputs()
        reference_judge = Judge()
        expected = evaluate(predictions, facts, articles, Tokenizer(), NLI(), reference_judge)

        class CachedJudge:
            metadata = {"batch_size": 16}

            def prepare(self, calls):
                self.calls = calls
                self.cache = {key: Judge().score(*value) for key, value in calls.items()}

            def score(self, metric, data):
                return self.cache[key_for(metric, data)]

        cached, nli = CachedJudge(), NLI()
        actual = batched_evaluate(predictions, facts, articles, Tokenizer(), nli, cached)
        self.assertEqual(actual["metrics"], expected["metrics"])
        self.assertEqual(actual["requests"], expected["requests"])
        self.assertEqual(actual["pairs"], expected["pairs"])
        self.assertEqual(set(cached.calls), {key_for(*call) for call in reference_judge.calls})
        self.assertEqual(len(nli.pairs), 32)

    def test_left_padding_and_independent_eos_trimming(self):
        import torch

        class Batch(dict):
            def to(self, device):
                return self

        tokenizer = Mock(pad_token_id=0)
        tokenizer.apply_chat_template.return_value = "prompt"
        tokenizer.encode.return_value = [1, 2]
        tokenizer.return_value = Batch(input_ids=torch.tensor([[1, 2], [1, 2]]))
        tokenizer.decode.side_effect = ["<score>4</score>", "<score>5</score>"]
        judge = BatchedJudge.__new__(BatchedJudge)
        judge.tokenizer, judge.torch, judge.metadata = tokenizer, torch, {}
        judge.max_new_tokens, judge.max_length = 4, 100
        judge.model = Mock(device="cpu", generation_config=SimpleNamespace(eos_token_id=[9]))
        judge.model.generate.return_value = torch.tensor([[1, 2, 4, 9, 0, 0], [1, 2, 5, 6, 9, 0]])
        calls = {key_for("RD", {"summary": s}): ("RD", {"summary": s}) for s in ("a", "b")}
        with redirect_stdout(StringIO()):
            judge.prepare(calls)
        self.assertEqual(tokenizer.padding_side, "left")
        self.assertEqual([r["output_tokens"] for r in judge.cache.values()], [2, 3])
        self.assertEqual([r["score"] for r in judge.cache.values()], [4, 5])
        self.assertEqual(tokenizer.decode.call_args_list[0].args[0], [4, 9])
        self.assertEqual(tokenizer.decode.call_args_list[1].args[0], [5, 6, 9])
        judge.model.generate.assert_called_once()


if __name__ == "__main__":
    unittest.main()
