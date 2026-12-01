"""One shared autoregressive adapter-training step and schedule builder."""
from __future__ import annotations

from dataclasses import dataclass



@dataclass(frozen=True)
class OptimizationConfig:
    learning_rate: float = 1e-4
    weight_decay: float = 0.01
    warmup_updates: int = 30
    total_updates: int = 1000
    gradient_clip: float = 1.0
    accumulation_steps: int = 1


def build_cosine_scheduler(optimizer, config: OptimizationConfig):
    if config.total_updates <= 0 or config.warmup_updates < 0:
        raise ValueError("invalid scheduler duration")
    try:
        from transformers import get_cosine_schedule_with_warmup
    except ImportError as exc:
        raise RuntimeError("Install transformers for the historical cosine schedule") from exc
    return get_cosine_schedule_with_warmup(optimizer, config.warmup_updates,
                                           config.total_updates)
