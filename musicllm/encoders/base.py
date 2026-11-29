"""Encoder-independent temporal feature contract."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping

import torch
from torch import Tensor


@dataclass
class FeatureStream:
    """A temporal stream: values [B,N,D], times [B,N], valid [B,N]."""

    values: Tensor
    times_s: Tensor
    valid: Tensor | None = None
    name: str = "stream"
    metadata: dict[str, Any] = field(default_factory=dict)

    def validate(self, batch_size: int | None = None) -> None:
        if self.values.ndim != 3:
            raise ValueError(f"{self.name}.values must be [B,N,D], got {tuple(self.values.shape)}")
        if self.times_s.ndim == 1:
            if self.times_s.shape[0] != self.values.shape[1]:
                raise ValueError(f"{self.name}: time and feature lengths differ")
        elif self.times_s.shape != self.values.shape[:2]:
            raise ValueError(f"{self.name}.times_s must be [N] or [B,N]")
        if batch_size is not None and self.values.shape[0] != batch_size:
            raise ValueError(f"{self.name}: batch size {self.values.shape[0]} != {batch_size}")
        if self.valid is not None and self.valid.shape != self.values.shape[:2]:
            raise ValueError(f"{self.name}.valid must match [B,N]")
        if not torch.isfinite(self.values).all():
            raise ValueError(f"{self.name}.values contains non-finite values")
        if not torch.isfinite(self.times_s).all():
            raise ValueError(f"{self.name}.times_s contains non-finite values")


@dataclass
class MusicalFeatures:
    """Named feature streams with explicit temporal coordinates and provenance."""

    streams: Mapping[str, FeatureStream]
    frame_rate_hz: float
    duration_s: float
    excerpt_start_s: float = 0.0
    schema_version: str = "musicllm.features.v1"
    encoder: str = "unknown"
    encoder_revision: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def validate(self) -> None:
        if not self.streams:
            raise ValueError("At least one feature stream is required")
        if self.frame_rate_hz <= 0 or self.duration_s <= 0:
            raise ValueError("frame rate and excerpt duration must be positive")
        batch = None
        for name, stream in self.streams.items():
            if name != stream.name:
                raise ValueError(f"Stream key {name!r} does not match name {stream.name!r}")
            stream.validate(batch)
            batch = stream.values.shape[0] if batch is None else batch
            times = (stream.times_s if stream.times_s.ndim == 2 else
                     stream.times_s[None].expand(stream.values.shape[0], -1))
            if stream.valid is None:
                valid = torch.ones_like(times, dtype=torch.bool)
            else:
                valid = stream.valid.bool()
            if torch.any(times[valid] < -1e-6) or torch.any(times[valid] >= self.duration_s + 1e-6):
                raise ValueError(f"{name}: valid feature times fall outside excerpt-relative [0,duration)")

    @property
    def batch_size(self) -> int:
        return next(iter(self.streams.values())).values.shape[0]


class MusicalFeatureEncoder:
    """Structural protocol for an encoder that returns temporal feature streams."""

    def extract(self, audio_or_spectrogram: Tensor, **kwargs: Any) -> MusicalFeatures:
        raise NotImplementedError

