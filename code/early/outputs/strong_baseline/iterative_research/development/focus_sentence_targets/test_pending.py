import importlib.util
from pathlib import Path
import sys
import unittest

root = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(root))
import scripts

for name in ("constrained_decoding", "iterative_strong"):
    spec = importlib.util.spec_from_file_location(f"scripts.{name}", Path(__file__).parent / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    setattr(scripts, name, module)
    spec.loader.exec_module(module)

suite = unittest.defaultTestLoader.discover(str(root / "tests"))
spec = importlib.util.spec_from_file_location("test_focus_targets_pending", Path(__file__).parent / "test_focus_targets.py")
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
suite.addTests(unittest.defaultTestLoader.loadTestsFromModule(module))
result = unittest.TextTestRunner(verbosity=2).run(suite)
raise SystemExit(not result.wasSuccessful())
