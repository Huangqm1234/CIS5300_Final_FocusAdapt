from contextlib import redirect_stdout, redirect_stderr
from io import StringIO
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import yaml

from src import cli
from test_baselines import ROOT, Generator, Tokenizer, synthetic_inputs


class CliTests(unittest.TestCase):
    def test_entrypoints_work_from_another_directory(self):
        with tempfile.TemporaryDirectory() as directory:
            for entry in ("simple-baseline.py", "strong-baseline.py", "score.py"):
                result = subprocess.run([sys.executable, "-B", str(ROOT / entry), "--help"],
                                        cwd=directory, capture_output=True, text=True)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertIn("usage:", result.stdout)

    def test_preview_and_generation_for_all_methods(self):
        for name in ("simple", "v1", "v2"):
            with self.subTest(method=name), tempfile.TemporaryDirectory() as directory:
                folder = Path(directory)
                split = folder / "dev"
                split.mkdir()
                article, request = synthetic_inputs(150)
                paired = dict(request, request_id="r2", focus_topic_id="a")
                (split / "articles.jsonl").write_text(json.dumps(article) + "\n")
                (split / "requests.jsonl").write_text("\n".join(map(json.dumps, (request, paired))) + "\n")
                config = yaml.safe_load((ROOT / "configs/model_qwen3_4b.yaml").read_text())
                config["local_dir"] = str(folder)
                (folder / "config.yaml").write_text(yaml.safe_dump(config))
                for filename in ("tokenizer.json", "tokenizer_config.json"):
                    (folder / filename).write_text("{}")
                output = folder / "predictions.jsonl"
                argv = ["baseline", "--model-config", str(folder / "config.yaml"), "--data-root", str(folder),
                        "--split", "dev", "--budget", "150", "--max-pairs", "1"]
                kind = "simple" if name == "simple" else "strong"
                if kind == "strong":
                    argv += ["--variant", name]
                tokenizer = Tokenizer()
                text = " Fact. " if kind == "simple" else "### A\nFact.\n\n### B\nFact.\n\n### C\nFact.  "
                generator = Generator(tokenizer, text)
                generator.dtype, generator.device = "mock", "mock"
                generator.runtime_metrics = lambda: {}
                with (patch("src.cli.load_output_tokenizer", return_value=(tokenizer, {})),
                      patch("src.cli.check_model_config", return_value=(folder, {})),
                      patch("src.experiment.check_model_config", return_value=(folder, {})),
                      patch("src.cli.Generator", return_value=generator) as strong_model,
                      patch("src.experiment.Generator", return_value=generator) as simple_model,
                      patch("src.runtime.environment_info", return_value={})):
                    preview = StringIO()
                    with patch.object(sys, "argv", argv + ["--dry-run"]), redirect_stdout(preview):
                        cli.main(kind)
                    self.assertEqual(json.loads(preview.getvalue())["calls_per_request"], 3 if kind == "simple" else 1)
                    strong_model.assert_not_called()
                    simple_model.assert_not_called()
                    with patch.object(sys, "argv", argv + ["--output", str(output)]), redirect_stdout(StringIO()):
                        cli.main(kind)
                    records = [json.loads(line) for line in output.read_text().splitlines()]
                    metadata = json.loads(output.with_suffix(".jsonl.meta.json").read_text())
                    self.assertEqual(len(records), 2)
                    self.assertEqual(len(generator.calls), 6 if kind == "simple" else 2)
                    self.assertEqual(metadata["status"], "complete")
                    self.assertEqual(metadata["completed_requests"], 2)
                    for record in records:
                        self.assertEqual(record["generation_metadata"]["run_fingerprint"], metadata["run_fingerprint"])
                        if kind == "strong":
                            self.assertEqual(record["generated_text"], text)
                            self.assertTrue(record["parser_diagnostics"]["structure_ok"])
                            self.assertEqual(record["generation_metadata"]["method"], f"pure-strong-{name}")
                    saved = output.read_bytes()
                    with (patch.object(sys, "argv", argv + ["--output", str(output)]),
                          redirect_stderr(StringIO()), self.assertRaises(SystemExit) as error):
                        cli.main(kind)
                    self.assertEqual(error.exception.code, 2)
                    self.assertEqual(output.read_bytes(), saved)


if __name__ == "__main__":
    unittest.main()
