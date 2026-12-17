from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import torch

from src import plan_generate, thinking_plan
from test_baselines import Tokenizer, synthetic_inputs
from test_plan_generate import TwoStageGenerator


class PlanTokenizer:
    pad_token_id = 4

    def convert_tokens_to_ids(self, token):
        return 2

    def decode(self, ids, skip_special_tokens):
        words = {1: "reasoning", 2: "</think>", 3: "  selected facts  ", 4: ""}
        return "".join(words[i] for i in ids)

    def apply_chat_template(self, messages, **options):
        assert options["enable_thinking"] is True
        return "thinking prompt"

    def __call__(self, prompt, **options):
        class Inputs(dict):
            def to(self, device):
                return self
        return Inputs(input_ids=torch.tensor([[9]]))


class ThinkingPlanTests(unittest.TestCase):
    def test_unfinished_reasoning_is_not_mislabeled_as_a_plan(self):
        reasoning, plan, closed = thinking_plan.split_plan(PlanTokenizer(), [1, 1])
        self.assertEqual(reasoning, "reasoningreasoning")
        self.assertEqual(plan, "")
        self.assertFalse(closed)

    def test_single_native_call_preserves_plan_and_records_decoding(self):
        model = SimpleNamespace(config=SimpleNamespace(max_position_embeddings=100),
                                generation_config=SimpleNamespace(eos_token_id=4),
                                generate=Mock(return_value=torch.tensor([[9, 1, 2, 3, 4]])))
        runtime = SimpleNamespace(manual_seed=Mock(), inference_mode=torch.inference_mode,
                                  cuda=SimpleNamespace(synchronize=Mock()))
        generator = SimpleNamespace(tokenizer=PlanTokenizer(), torch=runtime, device="cpu", model=model)
        plan, audit = thinking_plan.generate_plan(generator, [], 20)
        self.assertEqual(model.generate.call_count, 1)
        self.assertEqual(plan, "  selected facts  ")
        self.assertTrue(audit["plan_complete"])
        self.assertEqual(audit["seed"], 0)
        config = model.generate.call_args.kwargs["generation_config"]
        self.assertTrue(config.do_sample)
        self.assertEqual(config.max_new_tokens, 20)
        self.assertEqual(config.temperature, 0.6)

    def test_native_planning_and_summary_share_generator_and_only_two_calls(self):
        article, request = synthetic_inputs(300)
        tokenizer = Tokenizer()
        generator = TwoStageGenerator(tokenizer, "")
        with patch("src.thinking_plan.generate_plan", side_effect=lambda g, m, c: g.generate_body(m, c)) as native:
            record = plan_generate.generate_request(request, article, tokenizer, generator, "run",
                                                     plan_tokens=1024, thinking_plan=True)
        self.assertIs(native.call_args.args[0], generator)
        self.assertEqual([call[1] for call in generator.calls], [1024, 297])
        self.assertEqual(record["generation_metadata"]["generation_calls"], 2)
        self.assertIn(record["plan"], generator.calls[1][0][1]["content"])


if __name__ == "__main__":
    unittest.main()
