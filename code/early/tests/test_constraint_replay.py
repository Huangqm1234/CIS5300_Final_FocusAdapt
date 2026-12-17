from pathlib import Path
import unittest

from scripts import constrained_decoding as decoder, iterative_strong as research
from tests.test_strong_baseline import article, requests


class TraceReplayTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from transformers import AutoTokenizer
        cls.tokenizer = AutoTokenizer.from_pretrained(Path(__file__).resolve().parents[1] / "models/Qwen3-1.7B",
                                                     local_files_only=True, trust_remote_code=False)

    def test_full_raw_trace_replays_decimal_and_supported_period_decisions(self):
        import torch
        tokenizer = self.tokenizer
        prior_threads = torch.get_num_threads()
        torch.set_num_threads(1)
        self.addCleanup(torch.set_num_threads, prior_threads)
        for supported in (False, True):
            experiment = dict(id="trace-fixture", method="structure-constrained-single-call-direct-generation",
                              system_prompt="Use the supplied source.", user_template="{source}\n{user_request}\n{headings}",
                              decoder=dict(focus_sentences=1, background_period_margin=2.0, focus_period_margin=2.0))
            class FakeLogitGenerator:
                calls = 0

                def generate_constrained(self, messages, cap, topics, focus, budget, policy):
                    self.calls += 1
                    c = decoder.SectionConstraint(tokenizer, topics, focus, budget, cap, 0, tokenizer.eos_token_id,
                                                  policy["focus_sentences"], policy["background_period_margin"],
                                                  policy["focus_period_margin"])
                    body = ("Water supports living organisms through chemical processes." if supported
                            else "The measured value is 3.8 units.")
                    body_ids = tokenizer.encode(body, add_special_tokens=False)
                    ids = []
                    while len(ids) < cap:
                        offset = 0 if c.body_start is None else len(ids) - c.body_start
                        intended = body_ids[offset] if offset < len(body_ids) else tokenizer.eos_token_id
                        scores = torch.full((1, len(tokenizer)), -100.0)
                        scores[0, intended] = 10
                        prefix = "" if c.body_start is None else tokenizer.decode(ids[c.body_start:])
                        if supported and prefix.endswith("living organisms"):
                            scores[0, tokenizer.encode(".\n\n", add_special_tokens=False)[0]] = 9
                        chosen = int(c(torch.tensor([ids], dtype=torch.long), scores).argmax())
                        ids.append(chosen)
                        if chosen == tokenizer.eos_token_id:
                            break
                    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                                           enable_thinking=False)
                    raw = tokenizer.decode(ids, skip_special_tokens=False)
                    decoded = tokenizer.decode(ids, skip_special_tokens=True)
                    return decoded.strip(), dict(prompt_sha256=research.digest(prompt.encode()),
                                                 input_tokens=len(tokenizer.encode(prompt, add_special_tokens=False)),
                                                 generated_token_ids=ids, generated_tokens=len(ids), raw_generated_text=raw,
                                                 decoded_body_before_strip=decoded, cap_hit=len(ids) >= cap,
                                                 finish_reason="eos", constraint_events=c.events, forced_tokens=c.steps,
                                                 constraint_policy=decoder.POLICY_VERSION, inference_seconds=0.0)

            for budget in (150, 250):
                row = requests()[0].copy()
                row["budget_tokens"] = budget
                generator = FakeLogitGenerator()
                record = research.generate_request(row, article(), tokenizer, generator, experiment, "trace")
                self.assertEqual(generator.calls, 1)
                self.assertTrue(record["parser_diagnostics"]["structure_ok"])
                research.validate_records([record], [row], {"doc": article()}, tokenizer, experiment, "trace")
                reasons = [event["reason"] for event in record["generation_metadata"]["constraint_events"]]
                if supported:
                    self.assertEqual(reasons.count("model_supported_period"), 3)
                    self.assertEqual(record["generated_text"].count("Water supports living organisms."), 3)
                else:
                    self.assertEqual(reasons.count("decimal_continuation"), 3)
                    self.assertEqual(record["generated_text"].count("3.8 units."), 3)
