import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

from scripts import download_qwen3 as download
from scripts import smoke_test_qwen3 as smoke


class DownloadTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.directory = Path(self.temp.name)
        self.revision = "a" * 40
        self.info = SimpleNamespace(
            sha=self.revision,
            siblings=[SimpleNamespace(rfilename="config.json", size=2)],
        )
        self.api = self.enterContext(patch.object(download, "HfApi"))
        self.api.return_value.model_info.return_value = self.info
        self.enterContext(patch("sys.argv", ["download_qwen3.py", "--local-dir", str(self.directory)]))

    def test_interrupted_planning_preserves_revision_for_resume(self):
        with patch.object(download, "snapshot_download", side_effect=ConnectionError("interrupted")):
            with self.assertRaises(ConnectionError):
                download.main()
        metadata = json.loads((self.directory / "model_metadata.json").read_text())
        self.assertEqual(metadata["revision"], self.revision)
        self.assertEqual(metadata["download_status"], "pending")

        def snapshot(**kwargs):
            self.assertEqual(kwargs["revision"], self.revision)
            if kwargs.get("dry_run"):
                return [SimpleNamespace(file_size=2, will_download=True)]
            (self.directory / "config.json").write_text("{}")

        with patch.object(download, "snapshot_download", side_effect=snapshot):
            download.main()
        self.assertEqual(self.api.return_value.model_info.call_args.kwargs["revision"], self.revision)
        metadata = json.loads((self.directory / "model_metadata.json").read_text())
        self.assertEqual(metadata["download_status"], "complete")

    def test_insufficient_disk_does_not_start_download(self):
        plan = [SimpleNamespace(file_size=2**30, will_download=True)]
        with patch.object(download, "snapshot_download", return_value=plan) as snapshot:
            with patch.object(download.shutil, "disk_usage", return_value=SimpleNamespace(free=0)):
                with self.assertRaisesRegex(RuntimeError, "Insufficient disk"):
                    download.main()
        self.assertEqual(snapshot.call_count, 1)
        self.assertTrue(snapshot.call_args.kwargs["dry_run"])

    def test_existing_untracked_files_are_not_overwritten(self):
        checkpoint = self.directory / "config.json"
        checkpoint.write_text("existing content")
        with self.assertRaisesRegex(ValueError, "Existing files"):
            download.main()
        self.assertEqual(checkpoint.read_text(), "existing content")
        self.api.assert_not_called()


class InferenceTests(unittest.TestCase):
    def test_precision_uses_hardware_support_and_reserves_gpu_memory(self):
        for bf16, expected in [(True, torch.bfloat16), (False, torch.float16)]:
            with self.subTest(bf16=bf16):
                gpu = {"index": 0, "bf16_supported": bf16, "free_memory_bytes": 24 * smoke.GIB}
                dtype, quantization, memory = smoke.select_precision([gpu], 16 * smoke.GIB, {})
                self.assertEqual(dtype, expected)
                self.assertIsNone(quantization)
                self.assertEqual(memory, {0: 22 * smoke.GIB, "cpu": 0})

    def test_cuda_unavailable_stops_before_loading_model(self):
        with patch.object(smoke.AutoModelForCausalLM, "from_pretrained") as load:
            with self.assertRaisesRegex(RuntimeError, "CUDA is unavailable"):
                smoke.run_smoke_test(Path("unused"), {}, {"cuda_available": False}, {})
        load.assert_not_called()


if __name__ == "__main__":
    unittest.main()
