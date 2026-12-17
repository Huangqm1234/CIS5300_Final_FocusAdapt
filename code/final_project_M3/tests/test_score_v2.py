from collections import Counter
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from src import score
from src.glider import GliderJudge, build_prompt, parse_response


class Tokenizer:
    def encode(self, text, add_special_tokens=False):
        return text.split()


class NLI:
    metadata = {"device": "mock"}

    def __init__(self):
        self.pairs = []

    def predict(self, pairs):
        for sentence, fact in pairs:
            self.pairs.append((sentence, fact))

            yield (0.9 if sentence == fact else 0.1), 0.95


class Judge:
    metadata = {"device": "mock"}

    def __init__(self, fail_metric=None):
        self.calls = []
        self.fail_metric = fail_metric

    def score(self, metric, data):
        self.calls.append((metric, data))
        if metric == self.fail_metric:
            return parse_response("<reasoning>Unfinished feedback</reasoning><score>bad</score>")
        if metric == "topic":
            value = 5 if data["sentence"].startswith(data["candidate_topic"]["name"]) else 1
        elif metric == "FR":
            value = 5 if data["summary"].count(data["focus_topic"]["name"] + " ") == 2 else 2
        else:
            value = 4 if metric == "FF" else 5
        return parse_response(f"<reasoning>Feedback.</reasoning><highlight>Evidence</highlight><score>{value}</score>")


def inputs():
    articles = [{"doc_id": "doc", "title": "Example", "topics": [
        {"topic_id": topic, "label": name, "text": f"{name} one. {name} two."}
        for topic, name in (("a", "Alpha"), ("b", "Beta"))]}]
    facts = [{"fact_id": f"{topic}{number}", "doc_id": "doc", "topic_id": topic,
              "claim": f"{name} {number}.", "is_essential": True,
              "verification_status": "verified_by_team", "essentiality_status": "reviewed_by_team"}
             for topic, name in (("a", "Alpha"), ("b", "Beta")) for number in ("one", "two")]
    texts = ["### Alpha\nAlpha one. Alpha two. Beta one.\n\n### Beta\nOther noise.",
             "### Alpha\nAlpha one.\n\n### Beta\nBeta one. Beta two. Other noise."]
    predictions = [{"request_id": f"r{topic}", "pair_id": "p", "doc_id": "doc", "focus_topic_id": topic,
                    "required_topic_ids": ["a", "b"], "budget_tokens": 150, "generated_text": text,
                    "method": "SECRET_METHOD"} for topic, text in zip(("a", "b"), texts)]
    return predictions, facts, articles


class ScoreV2Tests(unittest.TestCase):
    def evaluate(self, predictions=None, facts=None, judge=None, classifier=None):
        original, gold, articles = inputs()
        return score.evaluate(original if predictions is None else predictions,
                              gold if facts is None else facts, articles, Tokenizer(),
                              classifier or NLI(), judge or Judge())

    def test_ten_metrics_match_hand_calculation(self):
        judge, nli = Judge(), NLI()
        result = self.evaluate(judge=judge, classifier=nli)
        self.assertEqual(set(result["metrics"]), set(score.METRIC_ORDER))
        self.assertEqual(result["metrics"], {"FEC": 100, "BEC": 50, "TG": 25, "EG": 50,
                                          "BU": 8, "Comp.": {"passed": 2, "total": 2},
                                          "FR": 5, "FF": 4, "RD": 5, "J-FG": 3})
        self.assertEqual(result["pairs"][0]["cross_focus_matrix"]["scores"], [[5, 2], [2, 5]])
        self.assertEqual(result["requests"][0]["semantic"]["topic_shares"], {"a": 50, "b": 25})
        self.assertEqual(result["requests"][0]["semantic"]["other_share"], 25)
        self.assertEqual(Counter(metric for metric, _ in judge.calls)["FR"], 4)
        self.assertEqual(len(nli.pairs), 2 * 4 * 4)
        self.assertEqual(result["warnings"], [])
        self.assertEqual(result["by_budget"]["150"]["metrics"], result["metrics"])
        for metric, data in judge.calls:
            self.assertNotIn("SECRET_METHOD", json.dumps(data))
            if metric == "topic":
                self.assertEqual(set(data), {"sentence", "candidate_topic"})

    def test_headings_do_not_filter_semantics_or_fact_coverage(self):
        predictions, _, _ = inputs()
        baseline = self.evaluate()
        for prediction in predictions:
            prediction["generated_text"] = prediction["generated_text"].replace("### Alpha\n", "").replace("### Beta\n", "")
        result = self.evaluate(predictions=predictions)
        for metric in ("FEC", "BEC", "TG", "EG", "J-FG"):
            self.assertEqual(result["metrics"][metric], baseline["metrics"][metric])
        self.assertEqual(result["metrics"]["Comp."], {"passed": 0, "total": 2})

    def test_soft_assignment_and_other_denominator(self):
        class SoftJudge:
            def score(self, metric, data):
                values = {"Alpha": 4, "Beta": 5, "Gamma": 1}
                value = values[data["candidate_topic"]["name"]] if data["sentence"] == "Shared sentence." else 1
                return {"score": value, "error": None}
        topics = [{"topic_id": name, "label": name, "text": name} for name in ("Alpha", "Beta", "Gamma")]
        result = score.semantic_distribution(["Shared sentence.", "Other noise."], topics, Tokenizer(), SoftJudge())
        self.assertEqual(result["relevance_matrix"], [[4, 5, 1], [1, 1, 1]])
        self.assertAlmostEqual(result["topic_shares"]["Alpha"], 100 * 3 / 14)
        self.assertAlmostEqual(result["topic_shares"]["Beta"], 100 * 4 / 14)
        self.assertEqual(result["topic_shares"]["Gamma"], 0)
        self.assertEqual(result["other_share"], 50)

    def test_repeated_facts_only_count_once_and_threshold_is_inclusive(self):
        _, facts, _ = inputs()
        decisions, error = score.fact_coverage(["Alpha one.", "Alpha one."], facts, NLI(), 0.9)
        self.assertIsNone(error)
        self.assertEqual(sum(fact["covered"] for fact in decisions), 1)
        self.assertEqual(score.essential_coverage(decisions), 25)

    def test_negative_gains_are_preserved(self):
        predictions, _, _ = inputs()
        predictions[0]["focus_topic_id"], predictions[1]["focus_topic_id"] = "b", "a"
        metrics = self.evaluate(predictions=predictions)["metrics"]
        self.assertEqual([metrics[key] for key in ("TG", "EG", "J-FG")], [-25, -50, -3])

    def test_zero_denominators_are_missing_not_zero(self):
        _, facts, _ = inputs()
        for fact in facts:
            if fact["topic_id"] == "a":
                fact["is_essential"] = False
        result = self.evaluate(facts=facts)
        self.assertIsNone(result["requests"][0]["metrics"]["FEC"])
        self.assertIsNone(result["metrics"]["EG"])
        self.assertEqual(result["metrics"]["FEC"], 100)
        self.assertEqual(result["eligibility"]["FEC"], {"valid": 1, "missing": 1, "total": 2})
        self.assertTrue(result["warnings"])

    def test_missing_pair_does_not_get_zero_gain(self):
        predictions, _, _ = inputs()
        result = self.evaluate(predictions=predictions[:1])
        for metric in score.PAIR_METRICS:
            self.assertIsNone(result["metrics"][metric])
        self.assertEqual(result["eligibility"]["TG"]["missing"], 1)

    def test_empty_text_has_no_semantic_denominator(self):
        predictions, _, _ = inputs()
        predictions[0]["generated_text"] = ""
        result = self.evaluate(predictions=predictions)
        row = result["requests"][0]
        self.assertEqual([row["metrics"][key] for key in ("FEC", "BEC", "BU")], [0, 0, 0])
        self.assertFalse(row["metrics"]["Comp."])
        self.assertIsNone(row["semantic"]["topic_shares"]["a"])
        self.assertIsNone(result["metrics"]["TG"])

    def test_judge_failure_preserves_raw_output_and_does_not_change_nli(self):
        result = self.evaluate(judge=Judge(fail_metric="topic"))
        self.assertIsNone(result["metrics"]["TG"])
        self.assertEqual(result["metrics"]["FEC"], 100)
        rating = result["requests"][0]["semantic"]["ratings"][0][0]
        self.assertIn("<score>bad</score>", rating["raw_output"])
        self.assertEqual(rating["feedback"], "Unfinished feedback")
        result = self.evaluate(judge=Judge(fail_metric="FR"))
        self.assertIsNone(result["metrics"]["FR"])
        self.assertIsNone(result["metrics"]["J-FG"])

    def test_partial_nli_failure_does_not_become_uncovered(self):
        class FailingNLI:
            def predict(self, pairs):
                yield 0.9, 0.1
                raise RuntimeError("NLI failed")
        result = self.evaluate(classifier=FailingNLI())
        for metric in ("FEC", "BEC", "EG"):
            self.assertIsNone(result["metrics"][metric])
        self.assertEqual(result["metrics"]["TG"], 25)
        self.assertEqual(result["requests"][0]["errors"]["NLI"], "NLI failed")

    def test_structure_is_recomputed_from_text_and_is_not_readability(self):
        predictions, _, _ = inputs()
        predictions[0]["parser_diagnostics"] = {"structure_ok": True}
        predictions[0]["generated_text"] = "### Alpha\nFact.\n### Beta\n"
        self.assertFalse(self.evaluate(predictions=predictions)["requests"][0]["metrics"]["Comp."])
        predictions[0]["generated_text"] = "### Alpha\nFact.\n### Beta\nUnfinished sentence"
        self.assertTrue(self.evaluate(predictions=predictions)["requests"][0]["metrics"]["Comp."])

    def test_budget_overrun_is_not_clipped(self):
        predictions, _, _ = inputs()
        for prediction in predictions:
            prediction["budget_tokens"] = 5
        self.assertEqual(self.evaluate(predictions=predictions)["metrics"]["BU"], 240)

    def test_sentence_splitting_removes_formatting_and_handles_wrapped_lines(self):
        text = "### Alpha\nDr. Smith explains\nthis. It works!\n\n- Another fact.\n**Beta**\nLast fact."
        self.assertEqual(score.split_units(text), ["Dr. Smith explains this.", "It works!", "Another fact.", "Last fact."])

    def test_cli_saves_raw_judgments_and_matrices(self):
        predictions, facts, articles = inputs()
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            for name, records in (("predictions", predictions), ("facts", facts), ("articles", articles)):
                (folder / f"{name}.jsonl").write_text("".join(json.dumps(record) + "\n" for record in records))
            argv = ["score.py", "--predictions", str(folder / "predictions.jsonl"),
                    "--gold-facts", str(folder / "facts.jsonl"), "--articles", str(folder / "articles.jsonl")]
            report = StringIO()
            with (patch.object(sys, "argv", argv), patch("src.score.NLIClassifier", return_value=NLI()),
                  patch("src.score.GliderJudge", return_value=Judge()),
                  patch("src.score.load_output_tokenizer", return_value=(Tokenizer(), {})), redirect_stdout(report)):
                score.main()
            result = json.loads((folder / "predictions.scores.json").read_text())
            self.assertIn("raw_output", result["requests"][0]["judge"]["FF"])
            self.assertEqual(result["pairs"][0]["cross_focus_matrix"]["scores"], [[5, 2], [2, 5]])
            self.assertIn("rubrics", result["run"])
            self.assertIn("Comp.: 2/2", report.getvalue())
            self.assertNotIn("FAS", report.getvalue())


class GliderProtocolTests(unittest.TestCase):
    def test_explicit_precision_loads_checkpoint_in_requested_dtype(self):
        import torch

        model = Mock(config=SimpleNamespace(max_position_embeddings=8192))
        model.to.return_value = model
        model.eval.return_value = model
        with patch("transformers.AutoModelForCausalLM.from_pretrained", return_value=model) as load, \
                patch("transformers.AutoTokenizer.from_pretrained"):
            judge = GliderJudge("PatronusAI/glider", "a" * 40, "cpu", Path("."), dtype="float16")
        self.assertEqual(load.call_args.kwargs["dtype"], torch.float16)
        self.assertEqual(judge.metadata["dtype"], "torch.float16")

    def test_adapter_uses_chat_greedy_decoding_and_rejects_context_overflow(self):
        import torch

        class Batch(dict):
            def to(self, device):
                return self

        judge = GliderJudge.__new__(GliderJudge)
        judge.torch = torch
        judge.tokenizer = Mock()
        judge.tokenizer.apply_chat_template.return_value = "Rendered chat"
        judge.tokenizer.return_value = Batch(input_ids=torch.tensor([[1, 2, 3]]),
                                             attention_mask=torch.tensor([[1, 1, 1]]))
        judge.tokenizer.decode.return_value = "<reasoning>Good.</reasoning><score>4</score>"
        judge.tokenizer.pad_token_id = 0
        judge.model = SimpleNamespace(device="cpu", generate=Mock(return_value=torch.tensor([[1, 2, 3, 9, 10]])))
        judge.max_length, judge.max_new_tokens = 20, 5
        result = judge.score("RD", {"summary": "Readable text."})
        self.assertEqual(result["score"], 4)
        self.assertEqual(result["input_tokens"], 3)
        self.assertEqual(result["output_tokens"], 2)
        self.assertEqual(judge.tokenizer.decode.call_args.args[0].tolist(), [9, 10])
        chat = judge.tokenizer.apply_chat_template.call_args.args[0]
        self.assertEqual(chat[0]["role"], "user")
        self.assertFalse(judge.model.generate.call_args.kwargs["do_sample"])
        self.assertEqual(judge.model.generate.call_args.kwargs["num_beams"], 1)
        judge.max_length = 7
        with self.assertRaisesRegex(ValueError, "source was not truncated"):
            judge.score("RD", {"summary": "Readable text."})
        self.assertEqual(judge.model.generate.call_count, 1)

    def test_score_parser(self):
        result = parse_response("<reasoning>Good.</reasoning><highlight>fact</highlight><score> 4 </score>")
        self.assertEqual(result["score"], 4)
        for text in ("Score: 4", "<score>6</score>", "<score>3.5</score>", "<score>4</score><score>2</score>"):
            self.assertIsNone(parse_response(text)["score"])

    def test_echoed_format_placeholder_is_not_a_second_score(self):
        for placeholder in ("<score>[The final integer score]</score>",
                            "<score>[The final integer score]</scorereasoning>"):
            result = parse_response(placeholder + "<reasoning>Actual feedback</reasoning><score>4</score>")
            self.assertEqual(result["score"], 4)
            self.assertEqual(result["feedback"], "Actual feedback")
        self.assertIsNone(parse_response("<score>6</score><score>4</score>")["score"])

    def test_focus_rubric_is_shared_by_own_and_cross_focus_calls(self):
        prompt = build_prompt("FR", {"summary": "Example", "focus_topic": "Alpha"})
        self.assertIn("necessary background", prompt)
        self.assertIn("<score>", prompt)
        self.assertIn("1:", prompt)
        self.assertIn("5:", prompt)


if __name__ == "__main__":
    unittest.main()
