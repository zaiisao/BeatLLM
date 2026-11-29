"""One shared autoregressive adapter-training step and schedule builder."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable

import torch
from torch import Tensor


@dataclass(frozen=True)
class OptimizationConfig:
    learning_rate: float = 1e-4
    weight_decay: float = 0.01
    warmup_updates: int = 30
    total_updates: int = 1000
    gradient_clip: float = 1.0
    accumulation_steps: int = 1


def build_optimizer(adapter: torch.nn.Module, config: OptimizationConfig):
    return torch.optim.AdamW(adapter.parameters(), lr=config.learning_rate,
                             weight_decay=config.weight_decay)


def build_cosine_scheduler(optimizer, config: OptimizationConfig):
    if config.total_updates <= 0 or config.warmup_updates < 0:
        raise ValueError("invalid scheduler duration")
    try:
        from transformers import get_cosine_schedule_with_warmup
    except ImportError as exc:
        raise RuntimeError("Install transformers for the historical cosine schedule") from exc
    return get_cosine_schedule_with_warmup(optimizer, config.warmup_updates,
                                           config.total_updates)


def train_step(model, features, question: str, target_ids: Tensor,
               optimizer, *, gradient_clip: float = 1.0,
               target_attention_mask: Tensor | None = None) -> dict[str, float]:
    """Compute target-token NLL, backpropagate into adapter, and update once."""
    model.train()
    model.backbone.model.eval()
    optimizer.zero_grad(set_to_none=True)
    result = model(features, question, target_ids,
                   target_attention_mask=target_attention_mask)
    loss = result["loss"]
    if not torch.isfinite(loss):
        raise FloatingPointError(f"non-finite response-token loss: {loss.detach().item()}")
    loss.backward()
    grad_norm = torch.nn.utils.clip_grad_norm_(model.adapter.parameters(), gradient_clip)
    if not torch.isfinite(grad_norm):
        raise FloatingPointError("non-finite adapter gradient norm")
    optimizer.step()
    return {"loss": float(loss.detach()), "gradient_norm": float(grad_norm),
            "target_tokens": float(target_ids.numel())}

