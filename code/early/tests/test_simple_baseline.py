from copy import deepcopy
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import torch
from transformers import BatchEncoding

from scripts import simple_baseline as baseline
from scripts import token_budget
from scripts.score import validate_inputs


class CharacterTokenizer:
    def encode(self, text, add_special_tokens=False):
        assert add_special_tokens is False
        return [ord(char) for char in text]

    def decode(self, tokens, skip_special_tokens=True):
        return "".join(chr(token) for token in tokens)


class MockGenerator:
    dtype, device = "mock", "mock-cuda"

    def __init__(self, body="One fact."):
        self.body, self.calls = body, []

    def generate_body(self, messages, cap):
        self.calls.append((messages, cap))
        ids = [ord(char) for char in self.body]
        return self.body, {"cap_hit": len(ids) >= cap, "generated_token_ids": ids,
                           "generated_tokens": len(ids), "raw_generated_text": self.body}


def article():
    return {"doc_id": "doc", "title": "Example", "annotation": "SECRET_GOLD",
            "topics": [{"topic_id": topic, "label": topic.upper(), "text": f"Source passage for {topic}."}
                       for topic in ("c", "a", "b")]}


def requests():
    return [{"request_id": f"r{budget}_{focus}", "pair_id": f"p{budget}", "doc_id": "doc",
             "focus_topic_id": focus, "required_topic_ids": ["c", "a", "b"], "budget_tokens": budget,
             "budget_scope": "answer_including_section_headings", "user_request": f"Prefer {focus} with more detail.",
             "annotation": "SECRET_GOLD"}
            for budget in (150, 250) for focus in ("a", "b")]


class DataAndMethodTests(unittest.TestCase):
    def test_equal_budget_remainders_and_focus_independence(self):
        for budget, count, expected in [(150, 3, [50]*3), (150, 5, [30]*5),
                                        (250, 3, [84, 83, 83]), (250, 5, [50]*5), (11, 4, [3, 3, 3, 2])]:
            with self.subTest(budget=budget, count=count):
                result = baseline.equal_allocations(budget, count)
                self.assertEqual(result, expected)
                self.assertEqual(sum(result), budget)
                self.assertLessEqual(max(result) - min(result), 1)
        plans = [baseline.section_plan(row, article(), CharacterTokenizer()) for row in requests()[2:]]
        self.assertEqual(plans[0], plans[1])
        self.assertEqual([p["topic_id"] for p in plans[0]], ["c", "a", "b"])
        self.assertEqual([p["target_tokens"] for p in plans[0]], [84, 83, 83])

    def test_invalid_allocations_fail_clearly(self):
        for budget, count in [(0, 3), (True, 3), (150, 0), (1.5, 3)]:
            with self.assertRaisesRegex(ValueError, "positive integers"):
                baseline.equal_allocations(budget, count)

    def test_prompt_contains_all_source_and_user_but_no_annotation_fields(self):
        request = requests()[0]
        plan = baseline.section_plan(request, article(), CharacterTokenizer())[0]
        messages = baseline.build_messages(request, article(), plan)
        text = "\n".join(message["content"] for message in messages)
        self.assertIn(request["user_request"], text)
        for topic in article()["topics"]:
            self.assertIn(topic["text"], text)
        self.assertIn("take precedence", messages[0]["content"])
        self.assertIn("equally", text)
        self.assertIn("Current topic: C", text)
        self.assertIn("Overall answer target: 150", text)
        self.assertNotIn("SECRET_GOLD", text)

    def test_heading_body_budget_and_safety_cap(self):
        plan = baseline.section_plan(requests()[0], article(), CharacterTokenizer())[0]
        self.assertEqual(plan["heading"], "### C\n")
        self.assertEqual(plan["heading_tokens"], 6)
        self.assertEqual(plan["body_target_tokens"], 44)
        self.assertEqual(plan["safety_cap"], 100)
        short = deepcopy(requests()[0])
        short["budget_tokens"] = 30
        self.assertEqual(baseline.section_plan(short, article(), CharacterTokenizer())[0]["safety_cap"], 64)
        short["budget_tokens"] = 3
        with self.assertRaisesRegex(ValueError, "cannot fit heading"):
            baseline.section_plan(short, article(), CharacterTokenizer())

    def test_generated_sections_are_verbatim_ordered_and_never_budget_truncated(self):
        generator = MockGenerator("x" * 100)
        result = baseline.generate_request(requests()[0], article(), CharacterTokenizer(), generator, "run")
        self.assertEqual(list(result["topic_sections"]), ["c", "a", "b"])
        self.assertEqual(result["generated_text"], "\n\n".join(f"### {t}\n" + "x" * 100 for t in ("C", "A", "B")))
        self.assertEqual(result["generation_metadata"]["actual_output_tokens"], 322)
        self.assertGreater(result["generation_metadata"]["actual_output_tokens"], result["budget_tokens"])
        self.assertTrue(all(d["cap_hit"] for d in result["generation_metadata"]["topics"].values()))
        self.assertEqual(len(generator.calls), 3)
        validate_inputs([result], [])

    def test_complete_pair_selection_preserves_order_and_budgets(self):
        rows = requests()
        self.assertEqual(baseline.select_pairs(rows, 1), rows[:2])
        self.assertEqual(baseline.select_pairs(rows, 2), rows)
        self.assertEqual(baseline.select_pairs(rows, 10), rows)
        self.assertEqual([r["budget_tokens"] for r in baseline.select_pairs(rows)], [150, 150, 250, 250])
        with self.assertRaisesRegex(ValueError, "positive"):
            baseline.select_pairs(rows, 0)

    def write_inputs(self, directory, articles=None, rows=None):
        root = Path(directory) / "dev"
        root.mkdir(exist_ok=True)
        for filename, records in (("articles.jsonl", articles if articles is not None else [article()]),
                                  ("requests.jsonl", rows if rows is not None else requests())):
            (root / filename).write_text("".join(json.dumps(row) + "\n" for row in records))

    def test_loader_reads_only_article_and_request_files(self):
        with tempfile.TemporaryDirectory() as directory:
            self.write_inputs(directory)

            (Path(directory) / "dev/facts.jsonl").mkdir()
            with patch.object(baseline, "read_jsonl", wraps=baseline.read_jsonl) as reader:
                articles, rows = baseline.load_inputs(directory, "dev")
            self.assertEqual([call.args[0].name for call in reader.call_args_list], ["articles.jsonl", "requests.jsonl"])
            self.assertEqual(len(rows), 4)
            self.assertEqual(list(articles), ["doc"])

    def test_bad_joins_topics_duplicates_budgets_and_pairs(self):
        cases = []
        rows = requests(); rows[0]["doc_id"] = "missing"; cases.append(([article()], rows, "missing article"))
        rows = requests(); rows[0]["required_topic_ids"] = ["a", "b", "c"]; cases.append(([article()], rows, "source order"))
        rows = requests(); rows[0]["required_topic_ids"] = ["c", "a", "missing"]; cases.append(([article()], rows, "missing topic"))
        rows = requests(); rows[0]["budget_tokens"] = 0; cases.append(([article()], rows, "positive"))
        rows = requests(); rows[1]["budget_tokens"] = 149; cases.append(([article()], rows, "mismatched"))
        rows = requests(); rows[1]["focus_topic_id"] = "a"; cases.append(([article()], rows, "different focus"))
        rows = requests(); rows[0]["focus_topic_id"] = "missing"; cases.append(([article()], rows, "not required"))
        rows = requests(); rows.append(deepcopy(rows[0])); cases.append(([article()], rows, "duplicate request_id"))
        cases.append(([article()], requests()[:1], "exactly two"))
        cases.append(([article(), article()], requests(), "duplicate article"))
        source = article(); source["topics"].append(deepcopy(source["topics"][0])); cases.append(([source], requests(), "duplicate topic_id"))
        for articles, rows, error in cases:
            with self.subTest(error=error), tempfile.TemporaryDirectory() as directory:
                self.write_inputs(directory, articles, rows)
                with self.assertRaisesRegex(ValueError, error):
                    baseline.load_inputs(directory, "dev")


class InferenceTests(unittest.TestCase):
    def test_model_and_checkpoint_must_remain_pinned(self):
        config = {"model_id": baseline.MODEL_ID, "revision": baseline.MODEL_REVISION, "local_dir": "models/Qwen3-1.7B",
                  "enable_thinking": False, "generation": {"do_sample": False, "num_beams": 1, "repetition_penalty": 1.0}}
        metadata = {"repo_id": baseline.MODEL_ID, "revision": baseline.MODEL_REVISION, "download_status": "complete"}
        with patch.object(Path, "read_text", return_value=json.dumps(metadata)):
            self.assertEqual(baseline.check_model_config(config)[1], config["generation"])
        for field, value in [("model_id", "Qwen/Qwen3-8B"), ("revision", "b" * 40), ("enable_thinking", True)]:
            broken = deepcopy(config); broken[field] = value
            with self.assertRaises(ValueError):
                baseline.check_model_config(broken)
        metadata["revision"] = "b" * 40
        with patch.object(Path, "read_text", return_value=json.dumps(metadata)), self.assertRaisesRegex(ValueError, "provenance"):
            baseline.check_model_config(config)

    def test_no_cuda_prevents_model_loading(self):
        with patch("torch.cuda.is_available", return_value=False), patch("transformers.AutoModelForCausalLM.from_pretrained") as load:
            with self.assertRaisesRegex(RuntimeError, "CPU generation is disabled"):
                baseline.Generator(Path("unused"), Mock(), {})
            load.assert_not_called()

    def test_local_gpu_only_loading_precision_and_eval(self):
        for bf16, dtype in [(True, torch.bfloat16), (False, torch.float16)]:
            model = Mock()
            model.eval.return_value = model
            model.parameters.return_value = [SimpleNamespace(device=torch.device("cuda:0"))]
            model.buffers.return_value = []
            with patch("torch.cuda.is_available", return_value=True), patch("torch.cuda.is_bf16_supported", return_value=bf16), \
                    patch("transformers.AutoModelForCausalLM.from_pretrained", return_value=model) as load:
                baseline.Generator(Path("local"), Mock(), {})
                self.assertEqual(load.call_args.kwargs["dtype"], dtype)
                self.assertTrue(load.call_args.kwargs["local_files_only"])
                self.assertFalse(load.call_args.kwargs["trust_remote_code"])
                self.assertEqual(load.call_args.kwargs["device_map"], {"": 0})
                model.eval.assert_called_once()
                model.buffers.return_value = [SimpleNamespace(device=torch.device("cpu"))]
                with self.assertRaisesRegex(RuntimeError, "offloaded"):
                    baseline.Generator(Path("local"), Mock(), {})

    def fake_engine(self, raw=" Body. <eos>"):
        engine = baseline.Generator.__new__(baseline.Generator)
        engine.torch, engine.device = torch, torch.device("cpu")
        engine.decoding = {"do_sample": False, "num_beams": 1, "repetition_penalty": 1.0}
        engine.tokenizer = Mock()
        engine.tokenizer.apply_chat_template.return_value = "Prompt<think>\n\n</think>\n\n"
        engine.tokenizer.return_value = BatchEncoding({"input_ids": torch.tensor([[1, 2, 3]])})
        engine.tokenizer.pad_token_id = 0
        engine.tokenizer.decode.side_effect = lambda ids, skip_special_tokens: "  Body. \n" if skip_special_tokens else raw

        def generate(**kwargs):
            self.assertTrue(torch.is_inference_mode_enabled())
            self.assertEqual(kwargs["generation_config"].max_new_tokens, 3)
            self.assertFalse(kwargs["generation_config"].do_sample)
            self.assertEqual(kwargs["generation_config"].num_beams, 1)
            return torch.tensor([[1, 2, 3, 7, 8, 99]])

        engine.model = SimpleNamespace(config=SimpleNamespace(max_position_embeddings=100),
                                       generation_config=SimpleNamespace(eos_token_id=[99]), generate=generate)
        return engine

    def test_generated_only_decode_thinking_disabled_and_cap_recorded(self):
        engine = self.fake_engine()
        with patch("torch.cuda.synchronize"):
            body, audit = engine.generate_body([], 3)
        self.assertEqual(body, "Body.")
        self.assertEqual(audit["generated_token_ids"], [7, 8, 99])
        self.assertEqual(audit["input_tokens"], 3)
        self.assertEqual(audit["decoded_body_before_strip"], "  Body. \n")
        self.assertTrue(audit["cap_hit"])
        self.assertEqual(audit["finish_reason"], "eos")
        for call in engine.tokenizer.decode.call_args_list:
            self.assertEqual(call.args[0], [7, 8, 99])
        self.assertFalse(engine.tokenizer.apply_chat_template.call_args.kwargs["enable_thinking"])

    def test_generated_thinking_or_overlong_prompts_are_rejected(self):
        engine = self.fake_engine("<think>reasoning</think>")
        with patch("torch.cuda.synchronize"), self.assertRaisesRegex(RuntimeError, "thinking tokens"):
            engine.generate_body([], 3)
        engine.model.config.max_position_embeddings = 5
        with self.assertRaisesRegex(ValueError, "no input is truncated"):
            engine.generate_body([], 3)


class ResumeTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.output = Path(self.temp.name) / "predictions.jsonl"
        self.rows, self.articles = requests()[:2], {"doc": article()}
        self.tokenizer, self.identity, self.fingerprint = CharacterTokenizer(), {"config": "v1"}, "fingerprint"

    def prepare(self, resume=False):
        return baseline.prepare_output(self.output, self.identity, self.fingerprint, self.rows, self.articles, self.tokenizer, resume)

    def checkpoint(self, records):
        _, metadata, path = self.prepare()
        baseline.write_metadata(path, metadata)
        baseline.atomic_write(self.output, "".join(json.dumps(row) + "\n" for row in records))

    def record(self, index=0):
        return baseline.generate_request(self.rows[index], article(), self.tokenizer, MockGenerator(), self.fingerprint)

    def test_atomic_checkpoint_resumes_without_overwriting_or_duplicates(self):
        self.checkpoint([self.record()])
        original = self.output.read_bytes()
        with self.assertRaisesRegex(ValueError, "already exists"):
            self.prepare()
        records, _, _ = self.prepare(True)
        self.assertEqual([row["request_id"] for row in records], [self.rows[0]["request_id"]])
        self.assertEqual(self.output.read_bytes(), original)
        baseline.atomic_write(self.output, "".join(json.dumps(row) + "\n" for row in records + [self.record()]))
        with self.assertRaisesRegex(ValueError, "duplicate request_id"):
            self.prepare(True)

    def test_resume_rejects_missing_or_changed_provenance(self):
        with self.assertRaisesRegex(ValueError, "without run provenance"):
            self.prepare(True)
        self.checkpoint([self.record()])
        self.identity = {"config": "changed"}
        with self.assertRaisesRegex(ValueError, "provenance mismatch"):
            self.prepare(True)

    def test_resume_rejects_wrong_order_corrupt_text_and_wrong_allocation(self):
        self.checkpoint([self.record()])
        for mutation, message in [(lambda r: r.update(request_id="foreign"), "exact request-order prefix"),
                                  (lambda r: r["generation_metadata"].update(actual_output_tokens=0), "token count mismatch"),
                                  (lambda r: r["generation_metadata"]["topics"]["c"].update(target_tokens=99), "allocation"),
                                  (lambda r: r["generation_metadata"]["topics"]["c"].update(generated_token_ids=[99]), "token IDs")]:
            record = self.record(); mutation(record)
            baseline.atomic_write(self.output, json.dumps(record) + "\n")
            with self.assertRaisesRegex(ValueError, message):
                self.prepare(True)

    def test_interrupted_run_reuses_complete_requests_and_loads_model_once_per_attempt(self):
        generator = MockGenerator()
        original = generator.generate_body

        def fail_on_second_request(messages, cap):
            if len(generator.calls) == 3:
                raise RuntimeError("simulated interruption")
            return original(messages, cap)

        with patch.object(baseline, "check_model_config", return_value=(Path("local"), {})), \
                patch("scripts.smoke_test_qwen3.environment_info", return_value={"test": True}), \
                patch.object(baseline, "Generator", return_value=generator) as load:
            generator.generate_body = fail_on_second_request
            with self.assertRaisesRegex(RuntimeError, "simulated interruption"):
                baseline.run_generation(self.output, self.rows, self.articles, self.tokenizer, {}, self.identity, self.fingerprint)
            self.assertEqual(len(baseline.read_jsonl(self.output)), 1)
            load.assert_called_once()
            generator.generate_body = original
            baseline.run_generation(self.output, self.rows, self.articles, self.tokenizer, {}, self.identity, self.fingerprint, True)
            self.assertEqual(load.call_count, 2)
            self.assertEqual(len(generator.calls), 6)
            self.assertEqual([r["request_id"] for r in baseline.read_jsonl(self.output)], [r["request_id"] for r in self.rows])
            baseline.run_generation(self.output, self.rows, self.articles, self.tokenizer, {}, self.identity, self.fingerprint, True)
            self.assertEqual(load.call_count, 2)
        metadata = json.loads(self.output.with_suffix('.jsonl.meta.json').read_text())
        self.assertEqual(metadata["status"], "complete")
        self.assertEqual(len(metadata["attempts"]), 2)
        self.assertIn("simulated interruption", metadata["attempts"][0]["error"])


class CapGenerator(MockGenerator):
    

    def generate_body(self, messages, cap):
        self.body = "x" * cap
        body, audit = super().generate_body(messages, cap)
        audit.update(finish_reason="safety_cap", decoded_body_before_strip=body)
        return body, audit


class NonAdditiveTokenizer(CharacterTokenizer):
    def encode(self, text, add_special_tokens=False):


        tokens = super().encode(text, add_special_tokens)
        return tokens + [0] * (2 * text.count("\nx") + text.count("x\n\n###"))


class StrictBudgetTests(unittest.TestCase):
    def source_and_request(self, budget=150, count=3):
        source = article()
        source["topics"] = [{"topic_id": f"t{i}", "label": f"Topic {'x' * i}",
                             "text": f"Source {i}."} for i in range(count)]
        request = deepcopy(requests()[0])
        request.update(budget_tokens=budget, focus_topic_id="t0",
                       required_topic_ids=[t["topic_id"] for t in source["topics"]])
        return source, request

    def test_strict_caps_full_answers_and_focus_independence_for_all_budgets_and_topic_counts(self):
        for budget in (150, 250):
            for count in (3, 4, 5):
                with self.subTest(budget=budget, count=count):
                    source, request = self.source_and_request(budget, count)
                    tokenizer, generator = CharacterTokenizer(), CapGenerator()
                    plans = baseline.section_plan(request, source, tokenizer, "strict")
                    self.assertEqual([p["target_tokens"] for p in plans], baseline.equal_allocations(budget, count))
                    swapped = deepcopy(request); swapped["focus_topic_id"] = "t1"
                    self.assertEqual(plans, baseline.section_plan(swapped, source, tokenizer, "strict"))
                    result = baseline.generate_request(request, source, tokenizer, generator, "run", "strict")
                    self.assertLessEqual(len(tokenizer.encode(result["generated_text"])), budget)
                    self.assertEqual(len(generator.calls), count)
                    self.assertEqual(result["generated_text"], "\n\n".join(result["topic_sections"].values()))
                    self.assertEqual(list(result["topic_sections"]), request["required_topic_ids"])
                    for detail in result["generation_metadata"]["topics"].values():
                        self.assertGreater(detail["generation_cap"], 0)
                        self.assertEqual(detail["generation_cap"], detail["generated_tokens"])
                        self.assertEqual(detail["generation_cap"], detail["body_target_tokens"])
                        self.assertEqual(result["topic_sections"][detail["topic_id"]],
                                         detail["heading"] + "x" * detail["generation_cap"])
                        self.assertEqual(detail["finish_reason"], "body_budget_cap")
                        self.assertTrue(detail["incomplete_sentence"])
                    validate_inputs([result], [])

    def test_preceding_separator_is_charged_to_its_slot(self):
        plans = baseline.section_plan(requests()[0], article(), CharacterTokenizer(), "strict")
        self.assertEqual([p["fixed_overhead_tokens"] for p in plans], [6, 8, 8])
        self.assertEqual([p["separator_tokens"] for p in plans], [0, 2, 2])
        self.assertEqual([p["body_target_tokens"] for p in plans], [42, 40, 40])
        self.assertEqual(plans[0]["fixed_completion_tokens"], 22)
        self.assertEqual(plans[0]["future_body_reserve_tokens"], 6)

    def test_actual_prefix_future_headings_and_non_additive_boundaries(self):
        tokenizer, generator = NonAdditiveTokenizer(), CapGenerator()
        request = requests()[0]
        result = baseline.generate_request(request, article(), tokenizer, generator, "run", "strict")
        audit = result["generation_metadata"]
        self.assertLessEqual(audit["actual_output_tokens"], request["budget_tokens"])
        self.assertEqual(audit["actual_output_tokens"], len(tokenizer.encode(result["generated_text"])))
        self.assertNotEqual(audit["actual_output_tokens"], audit["section_token_total"] + 4)
        details = list(audit["topics"].values())
        self.assertEqual(details[1]["prefix_tokens"], len(tokenizer.encode(result["topic_sections"]["c"])))
        self.assertLess(details[-1]["generation_cap"], details[-1]["nominal_body_allowance"])

    def test_remaining_allowance_reserves_future_mandatory_text(self):
        tokenizer = CharacterTokenizer()
        allowance = token_budget.body_allowance(tokenizer, 35, 30, "1234567890", "### A\n", ["### Long\n"], "r/t")
        self.assertEqual(allowance["fixed_completion_tokens"], 29)
        self.assertEqual(allowance["generation_cap"], 1)
        with self.assertRaisesRegex(ValueError, "r/t.*cap=-"):
            token_budget.body_allowance(tokenizer, 30, 30, "1234567890", "### A\n", ["### Long\n"], "r/t")

    def test_impossible_heading_or_boundary_expansion_fails_visibly_without_trimming(self):
        short = deepcopy(requests()[0]); short["budget_tokens"] = 27
        with self.assertRaisesRegex(ValueError, "r150_a/c.*cannot fit heading"):
            baseline.section_plan(short, article(), CharacterTokenizer(), "strict")

        class ExpandingTokenizer(CharacterTokenizer):
            def encode(self, text, add_special_tokens=False):
                return super().encode(text, add_special_tokens) + [0] * (1000 if "x" in text else 0)

        generator = CapGenerator()
        with self.assertRaisesRegex(ValueError, "r150_a/c.*strict budget exceeded.*actual=.*budget=150"):
            baseline.generate_request(requests()[0], article(), ExpandingTokenizer(), generator, "run", "strict")
        self.assertEqual(len(generator.calls), 1)
        self.assertEqual(generator.body, "x" * 42)

    def test_model_ignoring_generation_cap_is_rejected_not_shortened(self):
        generator = MockGenerator("x" * 200)
        with self.assertRaisesRegex(ValueError, "r150_a/c.*exceeded generation cap"):
            baseline.generate_request(requests()[0], article(), CharacterTokenizer(), generator, "run", "strict")
        self.assertEqual(len(generator.calls), 1)
        self.assertEqual(generator.body, "x" * 200)

    def test_strict_prompt_body_only_sentence_and_no_gold(self):
        request = requests()[0]
        plan = baseline.section_plan(request, article(), CharacterTokenizer(), "strict")[0]
        messages = baseline.build_messages(request, article(), plan, "strict")
        text = "\n".join(m["content"] for m in messages)
        for topic in article()["topics"]:
            self.assertIn(topic["text"], text)
        self.assertIn(request["user_request"], text)
        self.assertIn("ONE short complete sentence", text)
        self.assertIn("NO heading or label", text)
        self.assertIn("at most 42 Qwen tokens", text)
        self.assertNotIn("SECRET_GOLD", text)

    def test_empty_incomplete_and_duplicate_bodies_are_flagged_verbatim(self):
        for body, empty, incomplete, duplicate in [("", True, False, False), ("A fact.", False, False, False),
                                                   ("A cut phrase", False, True, False),
                                                   ("### C\nA fact.", False, False, True)]:
            with self.subTest(body=body):
                result = baseline.generate_request(requests()[0], article(), CharacterTokenizer(),
                                                   MockGenerator(body), "run", "strict")
                detail = result["generation_metadata"]["topics"]["c"]
                self.assertEqual(detail["empty_body"], empty)
                self.assertEqual(detail["incomplete_sentence"], incomplete)
                self.assertEqual(detail["duplicated_heading"], duplicate)
                self.assertEqual(result["topic_sections"]["c"], "### C\n" + body)

    def test_eos_and_prompt_tokens_excluded_from_display_count(self):
        class EOSTokenizer(CharacterTokenizer):
            def decode(self, tokens, skip_special_tokens=True):
                return "".join("" if token == 0 and skip_special_tokens else "<eos>" if token == 0 else chr(token) for token in tokens)

        class EOSGenerator(MockGenerator):
            def generate_body(self, messages, cap):
                body, audit = super().generate_body(messages, cap)
                audit["generated_token_ids"].append(0)
                audit.update(generated_tokens=len(body) + 1, raw_generated_text=body + "<eos>", input_tokens=9999)
                return body, audit

        result = baseline.generate_request(requests()[0], article(), EOSTokenizer(), EOSGenerator(), "run", "strict")
        self.assertEqual(result["generation_metadata"]["actual_output_tokens"], 49)
        self.assertNotIn("<eos>", result["generated_text"])

    def test_strict_resume_preserves_mode_and_rejects_legacy_or_tampered_diagnostics(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "predictions.jsonl"
            rows, articles, tokenizer = requests()[:2], {"doc": article()}, CharacterTokenizer()
            identity = {"mode": "strict", "prompt_version": baseline.STRICT_PROMPT_VERSION}
            args = (output, identity, "strict-fingerprint", rows, articles, tokenizer)
            _, metadata, path = baseline.prepare_output(*args, False)
            baseline.write_metadata(path, metadata)
            record = baseline.generate_request(rows[0], article(), tokenizer, CapGenerator(), "strict-fingerprint", "strict")
            baseline.atomic_write(output, json.dumps(record) + "\n")
            original = output.read_bytes()
            saved, _, _ = baseline.prepare_output(*args, True)
            self.assertEqual(saved[0]["generation_metadata"]["mode"], "strict")
            self.assertEqual(output.read_bytes(), original)
            for bad in ({"mode": "legacy"}, {"mode": "strict", "prompt_version": "changed"}):
                with self.assertRaisesRegex(ValueError, "provenance mismatch"):
                    baseline.prepare_output(output, bad, "strict-fingerprint", rows, articles, tokenizer, True)
            record["generation_metadata"]["topics"]["c"]["incomplete_sentence"] = False
            baseline.atomic_write(output, json.dumps(record) + "\n")
            with self.assertRaisesRegex(ValueError, "diagnostic"):
                baseline.prepare_output(*args, True)

    def test_strict_and_legacy_identities_differ_and_hash_budget_helper(self):
        config = {"model_id": baseline.MODEL_ID, "revision": baseline.MODEL_REVISION, "local_dir": "mock-local"}
        with patch.object(Path, "read_bytes", return_value=b"fixture"):
            strict, strict_hash = baseline.run_identity(config, "dev", Path("mock-data"), requests(), Path("out"), "strict")
            legacy, legacy_hash = baseline.run_identity(config, "dev", Path("mock-data"), requests(), Path("out"), "legacy")
        self.assertNotEqual(strict_hash, legacy_hash)
        self.assertNotEqual(strict["prompt_sha256"], legacy["prompt_sha256"])
        self.assertEqual(strict["mode"], "strict")
        self.assertEqual(strict["prompt_version"], "equal-budget-strict-v2")
        self.assertIn("budget_helper_sha256", strict)
        self.assertEqual(legacy["safety_cap_rule"], "max(64, 2 * section_target_tokens)")

    def test_cli_defaults_to_strict_and_historical_directory_is_protected(self):
        config = {"local_dir": "local"}
        with patch("sys.argv", ["simple-baseline.py", "--split", "dev", "--output", "out", "--dry-run"]), \
                patch.object(Path, "read_text", return_value=json.dumps(config)), \
                patch.object(baseline, "check_model_config", return_value=(Path("local"), {})), \
                patch.object(baseline, "load_inputs", return_value=({"doc": article()}, requests())), \
                patch.object(baseline, "load_output_tokenizer", return_value=(CharacterTokenizer(), {})), \
                patch("builtins.print") as printer:
            baseline.main()
        preview = json.loads(printer.call_args.args[0])
        self.assertEqual(preview["mode"], "strict")
        self.assertEqual(set(preview["budget_previews"]), {"150", "250"})
        output = baseline.PROJECT_ROOT / "outputs/simple_baseline/qwen3_1_7b/new.jsonl"
        with self.assertRaisesRegex(ValueError, "Historical.*read-only"):
            baseline.run_generation(output, [], {}, None, {}, {"mode": "strict"}, "run")


if __name__ == "__main__":
    unittest.main()
