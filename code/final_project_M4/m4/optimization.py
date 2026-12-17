from typing import Protocol
from pathlib import Path


class PromptOptimizer(Protocol):
    def condition(self, input_ids, attention_mask) -> dict:
        
        ...

    def prepare_batches(self, articles, targets, weights) -> list: ...
    def losses(self, batch) -> tuple: ...
    def step(self, batch) -> dict: ...
    def audit(self) -> dict: ...
    def save(self, path: Path) -> None: ...
    def load(self, path: Path) -> None: ...


def create_optimizer(engine, cfg) -> PromptOptimizer:
    if cfg["method"] == "soft":
        from .soft import SoftPrompt
        return SoftPrompt(engine, cfg)
    if cfg["method"] in ("hard", "hybrid"):
        raise NotImplementedError("Reserved for a later phase")
    raise ValueError(f"Unknown prompt optimization method: {cfg['method']}")
