from statistics import mean
import json

from .core import M3, ROOT, read_yaml, score, write_metadata


class NoJudge:
    def score(self, metric, data):
        return {"score": None, "error": "GLIDER disabled for Phase 1"}


class Feedback:
    def __init__(self, tokenizer, articles):
        self.tokenizer = tokenizer
        self.articles = articles
        self.facts = score.read_jsonl(M3 / "data/train/facts.jsonl")
        cfg = read_yaml(M3 / "configs/scoring.yaml")
        folder = ROOT / "models" / cfg["model_id"].split("/")[-1]
        meta = json.loads((folder / "model_metadata.json").read_text())
        if (meta["repo_id"], meta["revision"], meta["download_status"]) != (
                cfg["model_id"], cfg["revision"], "complete"):
            raise ValueError("Unexpected NLI model")
        self.classifier = score.NLIClassifier(str(folder), cfg["revision"], "cuda", cfg["batch_size"],
                                              cfg["max_length"], ROOT / "models", True)
        self.classifier.metadata["model_id"] = cfg["model_id"]
        self.threshold = cfg["threshold"]

    def evaluate(self, predictions, path):
        docs = {r["doc_id"] for r in predictions}
        result = score.evaluate(predictions, [f for f in self.facts if f["doc_id"] in docs],
                                [self.articles[d] for d in sorted(docs)], self.tokenizer,
                                self.classifier, NoJudge(), self.threshold)
        result.update(nli=self.classifier.metadata, threshold=self.threshold, glider=False)
        write_metadata(path, result)
        for key in ("FEC", "BEC", "EG"):
            if result["eligibility"][key]["missing"]:
                raise RuntimeError(f"Missing {key}, inspect {path}")
        if result["metrics"]["Comp."]["total"] != len(predictions):
            raise RuntimeError("Incomplete structure checks")
        return result


def summarize(rows, result):
    m = result["metrics"]
    comp = m["Comp."]
    summary = mean(r["generation_metadata"]["generated_tokens"] for r in rows)
    planning = mean(r.get("planning_metadata", {}).get("generated_tokens", 0) for r in rows)
    inputs = mean(r["generation_metadata"]["input_tokens"] +
                  r.get("planning_metadata", {}).get("input_tokens", 0) for r in rows)

    utility = (m["FEC"] + m["BEC"] + m["EG"] + 100 * comp["passed"] / comp["total"]) / 4
    return dict(FEC=m["FEC"], BEC=m["BEC"], EG=m["EG"], completeness=comp,
                summary_tokens=summary, planning_tokens=planning, generated_tokens=summary + planning,
                input_tokens=inputs, selection_score=utility)


def teacher_weights(result):
    
    weights = {}
    for row in result["requests"]:
        m = row["metrics"]
        quality = (m["FEC"] / 100 + m["BEC"] / 100 + float(m["Comp."])) / 3
        weights[row["request_id"]] = 0.5 + quality
    return weights
