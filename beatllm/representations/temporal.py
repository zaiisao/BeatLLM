"""Interleave musical latents with native timestamp-token embeddings."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import torch
from torch import Tensor


@dataclass(frozen=True)
class AnchorConfig:
    frame_rate_hz: float = 50.0
    duration_s: float = 5.0
    decimals: int = 2
    coordinate_version: str = "v2_crop_relative"

    def __post_init__(self):
        if self.frame_rate_hz <= 0 or self.duration_s <= 0 or self.decimals < 0:
            raise ValueError("invalid timestamp-anchor configuration")
        if self.coordinate_version not in {"v2_crop_relative", "legacy_record_absolute"}:
            raise ValueError(f"unsupported coordinate version {self.coordinate_version!r}")


def timestamp_text(frame: int, config: AnchorConfig) -> str:
    return f"{frame / config.frame_rate_hz:.{config.decimals}f}:"


def timestamp_token_ids(tokenizer, frame: int, config: AnchorConfig) -> list[int]:
    return tokenizer(timestamp_text(frame, config), add_special_tokens=False)["input_ids"]


def interleave_explicit_anchors(
    frame_latents: Tensor,
    frame_times_s: Tensor,
    auxiliary_latents: Tensor,
    auxiliary_times_s: Tensor,
    tokenizer,
    embed_tokens: Callable[[Tensor], Tensor],
    config: AnchorConfig = AnchorConfig(),
    semantic_latents: Tensor | None = None,
    semantic_times_s: Tensor | None = None,
) -> Tensor:
    """Order by time, then anchor, frame, Grid, Subgrid and semantic slots."""
    expected = round(config.duration_s * config.frame_rate_hz)
    if frame_latents.shape[0] != expected or frame_times_s.shape != (expected,):
        raise ValueError(f"expected {expected} frame latents and timestamps")
    expected_times = torch.arange(expected, device=frame_times_s.device, dtype=frame_times_s.dtype)
    expected_times = expected_times * (1.0 / config.frame_rate_hz)
    if not torch.allclose(frame_times_s, expected_times, atol=1e-5, rtol=0):
        raise ValueError("frame coordinates must be crop-relative native 50-Hz positions")
    if auxiliary_times_s.shape != (len(auxiliary_latents),):
        raise ValueError("auxiliary times must match auxiliary latents")

    # Native embedding lookup is independent for each token. Keep variable-length
    # timestamp strings intact while avoiding one device transfer per frame.
    token_groups = [timestamp_token_ids(tokenizer, i, config) for i in range(expected)]
    token_ids = torch.tensor([token for group in token_groups for token in group],
                             dtype=torch.long, device=frame_latents.device)
    anchor_groups = embed_tokens(token_ids).split([len(group) for group in token_groups])

    # Python's sort is stable, preserving Grid before Subgrid on equal times.
    entries = []
    for i, time_s in enumerate(frame_times_s.tolist()):
        entries.append((time_s, 0, anchor_groups[i]))
        entries.append((time_s, 1, frame_latents[i:i + 1]))

    valid_aux = (auxiliary_times_s >= -1e-6) & (auxiliary_times_s < config.duration_s - 1e-9)
    for i, (time_s, valid) in enumerate(zip(auxiliary_times_s.tolist(), valid_aux.tolist())):
        if valid:
            entries.append((time_s, 2, auxiliary_latents[i:i + 1]))

    if semantic_latents is not None:
        if semantic_times_s is None or semantic_times_s.shape != (len(semantic_latents),):
            raise ValueError("semantic positions must match semantic latents")
        for i, time_s in enumerate(semantic_times_s.tolist()):
            if 0 <= time_s < config.duration_s:
                frame = round(time_s * config.frame_rate_hz)
                if abs(frame / config.frame_rate_hz - time_s) > 1e-4:
                    raise ValueError("semantic slots must align to exact 50-Hz timestamp anchors")
                entries.append((time_s, 3, semantic_latents[i:i + 1]))

    entries.sort(key=lambda entry: (entry[0], entry[1]))
    return torch.cat([entry[2] for entry in entries], dim=0).unsqueeze(0)


def compose_question_embeddings(musical_embeddings: Tensor, question_ids: Tensor,
                                embed_tokens: Callable[[Tensor], Tensor]) -> Tensor:
    if question_ids.ndim == 1:
        question_ids = question_ids.unsqueeze(0)
    question = embed_tokens(question_ids.to(musical_embeddings.device))
    return torch.cat((musical_embeddings.to(question.dtype), question), dim=1)
