"""Small typed configuration objects shared by command-line workflows."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
import os


def artifact_path(name: str, default: str | None = None) -> Path:
    """Resolve a configured artifact path without embedding host paths."""
    key = f"MUSICLLM_{name.upper()}"
    value = os.environ.get(key, default)
    if value is None:
        raise ValueError(f"Set {key} or provide this path in configuration")
    return Path(value).expanduser()


@dataclass(frozen=True)
class ModelConfig:
    encoder: str = "explore_this"
    backbone: str = "Qwen/Qwen3.5-9B"
    backbone_revision: str | None = "c202236235762e1c871ad0ccb60c8ee5ba337b9a"
    freeze_encoder: bool = True
    freeze_backbone: bool = True
    dtype: str = "bfloat16"
    device: str = "cuda"


@dataclass(frozen=True)
class RepresentationConfig:
    temporal: str = "explicit_anchor"
    semantic: str = "none"
    frame_rate_hz: float = 50.0
    excerpt_seconds: float = 5.0
    coordinate_version: str = "v2_crop_relative"
    timestamp_decimals: int = 2


@dataclass(frozen=True)
class TrainConfig:
    learning_rate: float = 1e-4
    weight_decay: float = 0.01
    warmup_updates: int = 30
    total_updates: int = 1000
    batch_size: int = 1
    gradient_accumulation: int = 1
    gradient_clip: float = 1.0
    seed: int = 271127
    checkpoint_every: int = 250
    validate_every: int = 250
    task_weights: dict[str, float] = field(default_factory=lambda: {"beat": 1.0})
    corpus_weights: dict[str, float] = field(default_factory=dict)


@dataclass(frozen=True)
class RunConfig:
    model: ModelConfig = field(default_factory=ModelConfig)
    representation: RepresentationConfig = field(default_factory=RepresentationConfig)
    training: TrainConfig = field(default_factory=TrainConfig)
    paths: dict[str, str] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)

