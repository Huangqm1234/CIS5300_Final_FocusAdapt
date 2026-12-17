from copy import deepcopy
import json
import os
from pathlib import Path
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "score_code_fp16"))
from src import score


class LoggedJudge(score.GliderJudge):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        import torch
        if torch.cuda.device_count() == 2:
            from accelerate import dispatch_model
            device_map = {"model.embed_tokens": 0, "model.rotary_emb": 0, "model.norm": 1, "lm_head": 1}
            device_map.update({f"model.layers.{i}": 0 if i < 16 else 1 for i in range(32)})
            self.model = dispatch_model(self.model, device_map=device_map)
            torch.cuda.empty_cache()
            self.metadata["device_map"] = device_map
        self.metadata["gpu_names"] = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
        self.cache = {}
        self.call_count = 0
        self.log_path = Path(os.environ["M3_JUDGE_LOG"])
        self.metadata["topic_batch_size"] = 1
        print("GLIDER ready: " + json.dumps(self.metadata), flush=True)

    def score(self, metric, data):
        key = json.dumps([metric, data], sort_keys=True, ensure_ascii=False)
        started = perf_counter()
        cached = key in self.cache
        if cached:
            result = deepcopy(self.cache[key])
        else:
            result = super().score(metric, data)
            if result.get("error") is None:
                self.cache[key] = deepcopy(result)
        self.call_count += 1
        elapsed = perf_counter() - started
        with self.log_path.open("a") as stream:
            stream.write(json.dumps({"call": self.call_count, "metric": metric, "data": data,
                                     "cached": cached, "seconds": elapsed, "result": result}, ensure_ascii=False) + "\n")
        if self.call_count % 5 == 0 or result.get("error"):
            print(f"GLIDER calls={self.call_count} metric={metric} score={result['score']} "
                  f"seconds={elapsed:.1f} cached={cached} error={result.get('error')}", flush=True)
        return result


if __name__ == "__main__":
    score.GliderJudge = LoggedJudge
    score.main()
