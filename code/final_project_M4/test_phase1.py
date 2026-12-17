import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch
from transformers import AutoTokenizer, Qwen3Config, Qwen3ForCausalLM
from final_project_M3.src import strong_v2
from m4.core import ROOT, read_yaml, split
from m4.feedback import Feedback, teacher_weights
from m4.generate import render, trim
from m4.optimization import create_optimizer
from m4.soft import summary_ce


class PhaseTests(unittest.TestCase):
    def setUp(self):
        self.cfg = read_yaml(ROOT / "phase1.yaml")
        self.articles, self.train, self.val = split(self.cfg)

    def test_pairs(self):
        self.assertEqual((len(self.train), len(self.val)), (16, 8))
        self.assertFalse({r["doc_id"] for r in self.train} & {r["doc_id"] for r in self.val})
        for rows in (self.train, self.val):
            for a, b in zip(rows[::2], rows[1::2]):
                self.assertEqual(a["pair_id"], b["pair_id"])
                self.assertNotEqual(a["focus_topic_id"], b["focus_topic_id"])
                self.assertEqual(a["budget_tokens"], 300)

    def test_disabled_strategies(self):
        for name in ("hard", "hybrid"):
            with self.assertRaises(NotImplementedError):
                create_optimizer(None, {"method": name})

    def test_ends_and_weights(self):
        self.assertEqual(trim([1, 2, 3, 3], [2, 3]), [1, 2])
        self.assertEqual(trim([1, 2], [3]), [1, 2])
        result = dict(requests=[dict(request_id=i, metrics={"FEC": 100*i, "BEC": 100*i,
                                                            "Comp.": bool(i)}) for i in range(2)])
        self.assertEqual(teacher_weights(result), {0: 0.5, 1: 1.5})

    def test_structure_uses_counts(self):
        feedback = Feedback.__new__(Feedback)
        feedback.articles = self.articles
        feedback.facts = [dict(fact_id=t["topic_id"], doc_id=a["doc_id"], topic_id=t["topic_id"],
                               is_essential=True, claim="Example.", verification_status="verified_by_team",
                               essentiality_status="reviewed_by_team")
                          for a in self.articles.values() for t in a["topics"]]
        feedback.classifier = SimpleNamespace(metadata={}, predict=lambda pairs: ((0.0, 0.0) for _ in pairs))
        feedback.tokenizer = SimpleNamespace(encode=lambda text, **kw: text.split())
        feedback.threshold = 0.5
        rows = [dict(r, generated_text="Missing headings.") for r in self.train[:2]]
        with tempfile.TemporaryDirectory() as folder:
            result = feedback.evaluate(rows, Path(folder) / "scores.json")
        self.assertEqual(result["metrics"]["Comp."], {"passed": 0, "total": 2})
        self.assertIsNone(result["metrics"]["FR"])

    def test_padding(self):
        logits = torch.randn(2, 3, 4, requires_grad=True)
        ce = summary_ce(logits, torch.tensor([[1, 2, 0], [3, -100, -100]]))
        ce.mean().backward()
        self.assertTrue(logits.grad[1, 1:].eq(0).all())
        self.assertTrue(logits.grad[1, 0].ne(0).any())

    def test_cached_ce_equals_full_sequence(self):

        torch.manual_seed(42)
        tok = AutoTokenizer.from_pretrained(ROOT / "models/Qwen3-4B", local_files_only=True, padding_side="left")
        model = Qwen3ForCausalLM(Qwen3Config(vocab_size=151936, hidden_size=32, intermediate_size=48,
                                             num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=1,
                                             head_dim=16, tie_word_embeddings=True)).eval()
        opt = create_optimizer(SimpleNamespace(model=model, tokenizer=tok, device="cpu"), self.cfg)
        a, b = self.train[:2]
        rows = [dict(a, generated_text="One fact."), dict(b, generated_text="Another longer summary.")]
        articles = {a["doc_id"]: self.articles[a["doc_id"]].copy()}
        art = articles[a["doc_id"]]
        art["topics"] = [dict(t, text="Some evidence.") for t in art["topics"]]
        batch, = opt.prepare_batches(articles, rows, {r["request_id"]: 1.0 for r in rows})
        ce, _ = opt.losses(batch)
        for i, row in enumerate(rows):
            prompt = render(tok, strong_v2.build_messages(row, art))
            inputs = opt.condition(**tok(prompt, add_special_tokens=False, return_tensors="pt"))
            y = opt.ids(row["generated_text"]).unsqueeze(0)
            x = torch.cat([inputs["inputs_embeds"], opt.embed(y)], 1)
            labels = torch.full(x.shape[:2], -100, dtype=torch.long)
            labels[:, -y.size(1):] = y
            ref = model(inputs_embeds=x, labels=labels, use_cache=False).loss
            torch.testing.assert_close(ce[i], ref, atol=1e-5, rtol=1e-5)
        self.assertGreater(opt.step(batch)["grad_norm"], 0)
        self.assertFalse(any(p.requires_grad or p.grad is not None for p in model.parameters()))
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "soft.safetensors"
            opt.save(path)
            other = create_optimizer(SimpleNamespace(model=model, tokenizer=tok, device="cpu"), self.cfg)
            other.load(path)
            torch.testing.assert_close(opt.prompt, other.prompt, rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
