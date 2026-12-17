from collections import deque
import re
from time import perf_counter

from scripts.simple_baseline import Generator, digest
from scripts.strong_baseline import sentence_complete
from scripts.token_budget import count_tokens

POLICY_VERSION = "sentence-boundary-reserve-v6"


def focus_sentence_target(value, budget):
    
    target = value[str(budget)] if isinstance(value, dict) else value
    if not isinstance(target, int) or target < 1:
        raise ValueError("Focus sentence target must be a positive integer")
    return target


class SectionConstraint:
    def __init__(self, tokenizer, topics, focus_id, budget, cap, input_length, eos_id,
                 focus_sentences=2, background_period_margin=None, focus_period_margin=None):
        self.tokenizer, self.topics = tokenizer, topics
        self.budget, self.cap, self.input_length, self.eos_id = budget, cap, input_length, eos_id
        self.focus_id, self.focus_sentences = focus_id, focus_sentence_target(focus_sentences, budget)
        self.background_period_margin = background_period_margin
        self.focus_period_margin = focus_period_margin
        self.headings = [tokenizer.encode(("\n\n" if i else "") + f"### {t['label']}\n",
                                          add_special_tokens=False) for i, t in enumerate(topics)]
        self.period = tokenizer.encode(".", add_special_tokens=False)
        if len(self.period) != 1:
            raise ValueError("Constraint requires a single-token period")


        if sum(map(len, self.headings)) + 2 * len(topics) + 1 > cap:
            raise ValueError("Mandatory headings and minimum bodies cannot fit")
        self.index, self.body_start, self.sentence_count = 0, None, 0
        self.last_sentence_end = None
        self.deadline_closed = False
        self.queue = deque(self.headings[0])
        self.queue_kind = "heading"
        self.events = []
        self.steps = []
        self._mask_cache = {}
        self._legal_ids = None
        self._start_ids = None
        self.period_support_ids = []

    def _body(self, ids):
        return self.tokenizer.decode(ids[self.body_start:], skip_special_tokens=True)

    def future_reserve(self):
        return sum(len(h) for h in self.headings[self.index + 1:]) + 2 * (len(self.topics) - self.index - 1) + 1

    def _transition(self, ids, reason):
        self.events.append(dict(offset=len(ids), topic_id=self.topics[self.index]["topic_id"],
                                reason=reason, body=self._body(ids), future_reserve=self.future_reserve()))
        self.index += 1
        self.body_start = None
        self.sentence_count = 0
        self.last_sentence_end = None
        self.deadline_closed = False
        if self.index < len(self.topics):
            self.queue = deque(self.headings[self.index])
            self.queue_kind = "heading"
        else:
            self.queue = deque([self.eos_id])
            self.queue_kind = "eos"

    def forced_token(self, ids, continuation=None):
        
        if not self.queue and self.body_start is None:
            self.body_start = len(ids)
        if not self.queue:
            body = self._body(ids)
            if self.deadline_closed:
                self._transition(ids, "deadline_boundary")
                token = self.queue.popleft()
                self.steps.append(dict(offset=len(ids), token_id=token, kind=self.queue_kind))
                return token

            complete = sentence_complete(body) and not re.search(r"(?:\b(?:Dr|Mr|Ms|Prof|St|vs|etc|No)|\b[A-Za-z])\.$", body)
            if complete and re.search(r"\d\.$", body):
                if continuation is None or re.match(r"^\d", continuation):
                    complete = False
                    if continuation is not None:
                        self.events.append(dict(offset=len(ids), topic_id=self.topics[self.index]["topic_id"],
                                                reason="decimal_continuation", body=body, continuation=continuation))
            new_clause = body if self.last_sentence_end is None else body[self.last_sentence_end:]
            if complete and any(c.isalnum() for c in new_clause):
                self.sentence_count += 1
                self.last_sentence_end = len(body)
            target = self.focus_sentences if self.topics[self.index]["topic_id"] == self.focus_id else 1
            remaining = self.cap - len(ids)
            if body.strip() and complete and (self.sentence_count >= target or remaining <= self.future_reserve() + 2):
                self._transition(ids, "sentence_boundary")
            elif body.strip() and remaining <= self.future_reserve() + 1:


                self.events.append(dict(offset=len(ids), topic_id=self.topics[self.index]["topic_id"],
                                        reason="deadline_punctuation", body=body, future_reserve=self.future_reserve()))
                self.queue = deque(self.period)
                self.queue_kind = "deadline_punctuation"
                self.deadline_closed = True
        if self.queue:
            token = self.queue.popleft()
            self.steps.append(dict(offset=len(ids), token_id=token, kind=self.queue_kind))
            return token
        return None

    def _vocabulary(self, size):
        if self._legal_ids is not None:
            return
        special = set(self.tokenizer.all_special_ids)
        self._legal_ids, self._start_ids = [], []
        for token in range(min(size, len(self.tokenizer))):
            text = self.tokenizer.decode([token], skip_special_tokens=False)
            if text.startswith(".") and text.strip() == ".":
                self.period_support_ids.append(token)
            if token in special or not text or any(c in text for c in "\n\r#`*<>\ufffd"):
                continue
            self._legal_ids.append(token)
            if any(c.isalnum() for c in text) and not text.lstrip().startswith("_"):
                self._start_ids.append(token)

    def record_supported_period(self, ids, best_logit, period_logit):
        
        import math
        margin = self.focus_period_margin if self.topics[self.index]["topic_id"] == self.focus_id else self.background_period_margin
        if margin is None:
            return False
        body = self._body(ids)
        words = re.findall(r"[\w'-]+", body)
        incomplete_endings = {"of", "to", "with", "the", "a", "an", "and", "or", "by", "for", "as", "in",
                              "at", "on", "from", "between", "including", "such", "like", "no", "not", "than",
                              "that", "which", "its", "their", "is", "are", "was", "were", "be", "been",
                              "being", "has", "have", "had", "can", "may", "must", "will", "would", "should",
                              "could", "do", "does", "did"}
        if (len(words) < 3 or sentence_complete(body) or words[-1].lower() in incomplete_endings
                or body.count("(") != body.count(")") or body.count("[") != body.count("]")
                or body.count('"') % 2 or body.rstrip().endswith((",", ";", ":", "-"))
                or not math.isfinite(best_logit) or not math.isfinite(period_logit)
                or best_logit - period_logit > margin):
            return False
        self.events.append(dict(offset=len(ids), topic_id=self.topics[self.index]["topic_id"],
                                reason="model_supported_period", body=body,
                                best_legal_logit=best_logit, period_logit=period_logit))
        self.steps.append(dict(offset=len(ids), token_id=self.period[0], kind="model_supported_period"))
        return True

    def __call__(self, input_ids, scores):
        import torch
        if input_ids.shape[0] != 1:
            raise ValueError("Constraint supports exactly one request and one beam")
        ids = input_ids[0, self.input_length:].tolist()
        continuation = self.tokenizer.decode([int(scores[0].argmax())], skip_special_tokens=False)
        forced = self.forced_token(ids, continuation=continuation)
        if forced is not None:
            scores.fill_(-float("inf"))
            scores[0, forced] = 0
            return scores
        self._vocabulary(scores.shape[-1])



        period_logit = float(scores[0, self.period_support_ids].max())
        start = not self._body(ids).strip()
        key = (str(scores.device), start)
        if key not in self._mask_cache:
            mask = torch.ones(scores.shape[-1], dtype=torch.bool, device=scores.device)
            mask[self._start_ids if start else self._legal_ids] = False
            self._mask_cache[key] = mask
        scores[0, self._mask_cache[key]] = -float("inf")
        if int(scores[0].argmax()) != self.period[0] and self.record_supported_period(
                ids, float(scores[0].max()), period_logit):
            scores.fill_(-float("inf"))
            scores[0, self.period[0]] = 0
            return scores


        future = "".join(self.tokenizer.decode(h, skip_special_tokens=True) for h in self.headings[self.index + 1:])
        future_bodies = 2 * (len(self.topics) - self.index - 1)
        while True:
            token = int(scores[0].argmax())
            if not torch.isfinite(scores[0, token]):
                raise ValueError("No legal token fits the displayed budget; no repair")
            text = self.tokenizer.decode(ids + [token], skip_special_tokens=True)
            if count_tokens(self.tokenizer, text + "." + future) + future_bodies <= self.budget - 1:
                return scores
            scores[0, token] = -float("inf")


class ConstrainedGenerator(Generator):
    def generate_constrained(self, messages, cap, topics, focus_id, budget, policy):
        from transformers import GenerationConfig, LogitsProcessorList

        prompt = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        if not prompt.endswith("<think>\n\n</think>\n\n"):
            raise RuntimeError("Qwen template did not disable thinking")
        inputs = self.tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to(self.device)
        input_count = inputs["input_ids"].shape[-1]
        if input_count + cap > self.model.config.max_position_embeddings:
            raise ValueError("Full source exceeds model context")
        eos = self.model.generation_config.eos_token_id
        eos_ids = eos if isinstance(eos, list) else [eos]
        constraint = SectionConstraint(self.tokenizer, topics, focus_id, budget, cap, input_count,
                                       eos_ids[0], policy["focus_sentences"], policy.get("background_period_margin"),
                                       policy.get("focus_period_margin"))
        generation = GenerationConfig(**self.decoding, max_new_tokens=cap, eos_token_id=eos,
                                      pad_token_id=self.tokenizer.pad_token_id)
        self.torch.cuda.synchronize(self.device)
        started = perf_counter()
        with self.torch.inference_mode():
            output = self.model.generate(**inputs, generation_config=generation,
                                         logits_processor=LogitsProcessorList([constraint]))
        self.torch.cuda.synchronize(self.device)
        elapsed = perf_counter() - started
        ids = output[0, input_count:].tolist()
        raw = self.tokenizer.decode(ids, skip_special_tokens=False)
        decoded = self.tokenizer.decode(ids, skip_special_tokens=True)

        return decoded.strip(), dict(prompt_sha256=digest(prompt.encode()), input_tokens=input_count,
                                     generated_token_ids=ids, generated_tokens=len(ids), raw_generated_text=raw,
                                     decoded_body_before_strip=decoded, cap_hit=len(ids) >= cap,
                                     finish_reason="eos" if ids and ids[-1] in eos_ids else "safety_cap",
                                     inference_seconds=elapsed, constraint_policy=POLICY_VERSION,
                                     constraint_events=constraint.events, forced_tokens=constraint.steps)
