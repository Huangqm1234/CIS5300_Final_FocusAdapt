from dataclasses import dataclass

import torch
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence
from safetensors.torch import load_file, save_file
from transformers import DynamicCache
from final_project_M3.src import strong_v2

from .generate import render


@dataclass
class Batch:
    keys_values: list
    prefix_mask: torch.Tensor
    labels: torch.Tensor
    weights: torch.Tensor
    ids: list


def positions(mask):
    return (mask.long().cumsum(-1) - 1).masked_fill(mask == 0, 1)


def summary_ce(logits, labels):
    
    losses = F.cross_entropy(logits.float().transpose(1, 2), labels, ignore_index=-100, reduction="none")
    return losses.sum(1) / (labels != -100).sum(1)


class SoftPrompt:
    def __init__(self, engine, cfg):
        self.model = engine.model.eval().requires_grad_(False)
        self.embed = self.model.get_input_embeddings()
        self.device, self.tok, self.cfg = engine.device, engine.tokenizer, cfg
        self.suffix = self.ids("<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n")
        n = cfg["virtual_tokens"]
        seed = self.ids(cfg["init_text"])
        init = seed.repeat((n + len(seed) - 1) // len(seed))[:n]
        self.prompt = torch.nn.Parameter(self.embed(init).detach().float().clone())
        self.optimizer = torch.optim.AdamW([self.prompt], lr=cfg["learning_rate"], weight_decay=0.0)
        self.initial = self.prompt.detach().clone()
        self.versions = [p._version for p in self.model.parameters()]
        self.check_frozen()

    def ids(self, text):
        return torch.tensor(self.tok.encode(text, add_special_tokens=False),
                            device=self.device, dtype=torch.long)

    def check_frozen(self):
        params = list(self.model.parameters())
        if any(p.requires_grad or p.grad is not None for p in params):
            raise AssertionError("Base model received gradients")
        if [p._version for p in params] != self.versions:
            raise AssertionError("Base parameter was modified in place")
        if [id(p) for group in self.optimizer.param_groups for p in group["params"]] != [id(self.prompt)]:
            raise AssertionError("Unexpected trainable parameters")

    def split_prefix(self, input_ids, attention_mask):
        cut = input_ids.size(1) - self.suffix.numel()
        if cut < 1 or not torch.equal(input_ids[:, cut:], self.suffix.expand(len(input_ids), -1)):
            raise ValueError("Unexpected Qwen chat template")
        return input_ids[:, :cut], attention_mask[:, :cut]

    def continuation(self, batch_size):
        soft = self.prompt.to(self.embed.weight.dtype)
        return torch.cat([soft, self.embed(self.suffix)]).unsqueeze(0).expand(batch_size, -1, -1)

    def condition(self, input_ids, attention_mask):
        ids, mask = self.split_prefix(input_ids, attention_mask)
        tail = self.continuation(len(ids))
        return dict(inputs_embeds=torch.cat([self.embed(ids), tail], dim=1),
                    attention_mask=F.pad(mask, (0, tail.size(1)), value=1))

    @torch.no_grad()
    def prepare_batches(self, articles, targets, weights):


        batches = []
        size = self.cfg["batch_size"]
        for i in range(0, len(targets), size):
            rows = targets[i:i+size]
            texts = [render(self.tok, strong_v2.build_messages(r, articles[r["doc_id"]])) for r in rows]
            inputs = self.tok(texts, add_special_tokens=False, padding=True, return_tensors="pt").to(self.device)
            prefix, mask = self.split_prefix(**inputs)
            labels = [self.ids(r["generated_text"]) for r in rows]
            if not all(t.numel() for t in labels):
                raise ValueError("Empty target")
            cache = self.model.model(input_ids=prefix, attention_mask=mask, position_ids=positions(mask),
                                     use_cache=True).past_key_values
            ids = [r["request_id"] for r in rows]
            batches.append(Batch(list(cache), mask, pad_sequence(labels, batch_first=True, padding_value=-100),
                                 torch.tensor([weights[k] for k in ids], device=self.device), ids))
        return batches

    def losses(self, batch):
        y = batch.labels


        teacher_input = y[:, :-1].masked_fill(y[:, :-1] == -100, self.tok.pad_token_id)
        tail = self.continuation(len(y))
        x = torch.cat([tail, self.embed(teacher_input)], dim=1)
        mask = torch.cat([F.pad(batch.prefix_mask, (0, tail.size(1)), value=1), y[:, :-1] != -100], dim=1)
        output = self.model(inputs_embeds=x, attention_mask=mask, position_ids=positions(mask)[:, -x.size(1):],
                            past_key_values=DynamicCache(batch.keys_values), use_cache=True,
                            logits_to_keep=y.size(1))
        ce = summary_ce(output.logits, y)
        return ce, (ce * batch.weights).sum() / batch.weights.sum()

    def step(self, batch):
        self.optimizer.zero_grad(set_to_none=True)
        ce, objective = self.losses(batch)
        objective.backward()
        norm = torch.nn.utils.clip_grad_norm_([self.prompt], 1.0, error_if_nonfinite=True).item()
        if norm <= 0:
            raise AssertionError("Zero prompt gradient")
        self.optimizer.step()
        self.check_frozen()
        return dict(requests=batch.ids, ce=ce.detach().tolist(), weighted_ce=objective.item(),
                    grad_norm=norm, prompt_delta_l2=(self.prompt.detach() - self.initial).norm().item())

    def audit(self):
        self.check_frozen()
        return dict(prompt_parameters=self.prompt.numel(), base_versions_unchanged=True,
                    prompt_shape=list(self.prompt.shape), prompt_dtype=str(self.prompt.dtype),
                    base_dtype=str(self.embed.weight.dtype))

    def save(self, path):
        save_file({"prompt": self.prompt.detach().cpu()}, str(path), metadata={"placement": "before_user_im_end"})

    @torch.no_grad()
    def load(self, path):
        tensor = load_file(str(path))["prompt"]
        if tensor.shape != self.prompt.shape or not torch.isfinite(tensor).all():
            raise ValueError("Invalid prompt checkpoint")
        self.prompt.copy_(tensor)
