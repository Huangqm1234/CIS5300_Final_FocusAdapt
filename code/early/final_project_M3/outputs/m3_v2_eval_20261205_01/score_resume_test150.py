from copy import deepcopy
import hashlib
import json
from pathlib import Path

from score_logged_fp16 import LoggedJudge, score

ROOT = Path(__file__).resolve().parent
SAVED = ROOT / "scores/plan_test_b150.judge.jsonl"


class ResumeJudge(LoggedJudge):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.saved = [json.loads(line) for line in SAVED.read_text().splitlines()]
        self.metadata["resumed_serial_prefix"] = {
            "calls": len(self.saved), "path": str(SAVED),
            "sha256": hashlib.sha256(SAVED.read_bytes()).hexdigest(),
            "wrapper_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "policy": "Replay the original call sequence exactly, including null; infer only the remaining calls.",
        }

    def score(self, metric, data):
        if self.call_count >= len(self.saved):
            return super().score(metric, data)
        saved = self.saved[self.call_count]
        assert saved["call"] == self.call_count + 1
        assert (saved["metric"], saved["data"]) == (metric, data), "Saved evaluation call sequence changed"
        result = deepcopy(saved["result"])

        if result.get("error") is None:
            self.cache[json.dumps([metric, data], sort_keys=True, ensure_ascii=False)] = deepcopy(result)
        self.call_count += 1
        with self.log_path.open("a") as stream:
            stream.write(json.dumps({**saved, "replayed": True}, ensure_ascii=False) + "\n")
        if self.call_count == len(self.saved):
            print(f"Replayed {self.call_count} original serial FP16 calls; continuing remaining calls.", flush=True)
        return result


if __name__ == "__main__":
    score.GliderJudge = ResumeJudge
    score.main()
