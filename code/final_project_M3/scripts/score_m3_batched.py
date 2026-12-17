import json
from pathlib import Path

from src import score
from src.common import digest
from src.glider import GliderJudge, build_prompt, parse_response


def key_for(metric, data):
    return json.dumps([metric, data], sort_keys=True, ensure_ascii=False)


class CollectJudge:
    def __init__(self):
        self.calls = {}

    def score(self, metric, data):
        self.calls[key_for(metric, data)] = (metric, data)
        return {"score": None, "error": "Collecting inputs; no evaluation performed"}


class BatchedJudge(GliderJudge):
    def prepare(self, calls, batch_size=16):
        self.cache = {}
        self.metadata["batch_size"] = batch_size
        self.tokenizer.padding_side = "left"
        items = []
        for key, (metric, data) in calls.items():
            prompt = self.tokenizer.apply_chat_template(
                [{"role": "user", "content": build_prompt(metric, data)}],
                tokenize=False, add_generation_prompt=True)
            length = len(self.tokenizer.encode(prompt, add_special_tokens=False))
            if length + self.max_new_tokens > self.max_length:
                self.cache[key] = {"score": None, "error": "GLIDER context exceeded; source was not truncated",
                                   "raw_output": "", "feedback": "", "highlights": ""}
            else:
                items.append((length, key, prompt))

        items.sort(key=lambda item: item[0])
        for start in range(0, len(items), batch_size):
            batch = items[start:start + batch_size]
            inputs = self.tokenizer([item[2] for item in batch], padding=True, return_tensors="pt",
                                    add_special_tokens=False).to(self.model.device)
            width = inputs["input_ids"].shape[-1]
            with self.torch.inference_mode():
                outputs = self.model.generate(
                    **inputs, max_new_tokens=self.max_new_tokens, do_sample=False, num_beams=1,
                    repetition_penalty=1.0, use_cache=True, pad_token_id=self.tokenizer.pad_token_id)
            eos = self.model.generation_config.eos_token_id
            eos_ids = eos if isinstance(eos, list) else [eos]
            for (length, key, prompt), output in zip(batch, outputs, strict=True):
                generated = output[width:].tolist()
                stop = next((i + 1 for i, token in enumerate(generated) if token in eos_ids), len(generated))
                generated = generated[:stop]
                result = parse_response(self.tokenizer.decode(generated, skip_special_tokens=True))
                result.update(prompt_sha256=digest(prompt.encode()), input_tokens=length,
                              output_tokens=len(generated))
                self.cache[key] = result
            print(f"GLIDER completed {min(start + batch_size, len(items))}/{len(items)} judgments", flush=True)

    def score(self, metric, data):
        return self.cache[key_for(metric, data)]


original_evaluate = score.evaluate


def batched_evaluate(predictions, facts, articles, tokenizer, classifier, judge, threshold=0.5):
    collector = CollectJudge()

    original_evaluate(predictions, [], articles, tokenizer, None, collector, threshold)
    judge.prepare(collector.calls)
    result = original_evaluate(predictions, facts, articles, tokenizer, classifier, judge, threshold)
    result["judge_execution"] = {"batch_size": judge.metadata["batch_size"],
                                 "implementation_sha256": digest(Path(__file__).read_bytes())}
    return result


if __name__ == "__main__":
    score.GliderJudge = BatchedJudge
    score.evaluate = batched_evaluate
    score.main()
