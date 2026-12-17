import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock
from scripts.launch_budget_gpu import launch


class QueueLaunchTests(unittest.TestCase):
    def test_only_first_registered_job_can_run(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            (root/'queue_candidates.json').write_text(json.dumps({'gpu_jobs':['11','12'],'finalizer_job':'13'}))
            run=Mock(return_value=SimpleNamespace(returncode=0))
            self.assertEqual(launch(root,run,'11'),0)
            self.assertEqual(run.call_args_list[0].args[0],['scancel','12'])
            self.assertEqual(run.call_args_list[1].args[0][0],'bash')
            self.assertEqual(run.call_count,2)
            run.reset_mock()
            self.assertEqual(launch(root,run,'12'),0)
            run.assert_not_called()

    def test_foreign_job_cannot_claim_or_cancel(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            (root/'queue_candidates.json').write_text(json.dumps({'gpu_jobs':['11','12'],'finalizer_job':'13'}))
            run=Mock()
            with self.assertRaises(ValueError): launch(root,run,'99')
            run.assert_not_called()
            self.assertFalse((root/'launch_winner.json').exists())
