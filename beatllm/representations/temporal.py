"""Explicit absolute-time anchors using native language-model token embeddings."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import torch
from torch import Tensor

from ..encoders.base import MusicalFeatures


@dataclass(frozen=True)
class AnchorConfig:
    frame_rate_hz: float = 50.0
    duration_s: float = 5.0
    decimals: int = 2
    coordinate_version: str = "v2_crop_relative"

    def validate(self) -> None:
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
    """Return `[1,L,H]` tokens ordered as anchor, frame latent, then aux.

    This intentionally reproduces the historical per-frame order: for each
    50-Hz frame, native Qwen embeddings of ``"t: "`` are followed by that
    frame latent; Grid/Subgrid latents at the same time follow in input stream
    order. Auxiliary source identities are already encoded by the adapter.
    """
    config.validate()
    if frame_latents.ndim != 2 or auxiliary_latents.ndim != 2:
        raise ValueError("latents must be [N,H] for one excerpt")
    if frame_latents.shape[-1] != auxiliary_latents.shape[-1]:
        raise ValueError("frame and auxiliary latent widths differ")
    if frame_times_s.ndim != 1 or frame_times_s.numel() != frame_latents.shape[0]:
        raise ValueError("frame times must match frame latents")
    if auxiliary_times_s.ndim != 1 or auxiliary_times_s.numel() != auxiliary_latents.shape[0]:
        raise ValueError("auxiliary times must match auxiliary latents")
    if semantic_latents is not None:
        if semantic_times_s is None or semantic_latents.ndim != 2 or semantic_times_s.ndim != 1:
            raise ValueError("semantic latents and one-dimensional times must be supplied together")
        if semantic_times_s.numel() != semantic_latents.shape[0] or semantic_latents.shape[-1] != frame_latents.shape[-1]:
            raise ValueError("semantic positions and embedding widths do not align")
    expected = round(config.duration_s * config.frame_rate_hz)
    if frame_latents.shape[0] != expected:
        raise ValueError(f"expected {expected} frame latents, got {frame_latents.shape[0]}")
    frame_period = 1.0 / config.frame_rate_hz
    expected_times = torch.arange(expected, device=frame_times_s.device, dtype=frame_times_s.dtype) * frame_period
    if not torch.allclose(frame_times_s, expected_times, atol=1e-5, rtol=0):
        raise ValueError("frame coordinates must be crop-relative native 50-Hz positions")
    valid_aux = (auxiliary_times_s >= -1e-6) & (auxiliary_times_s < config.duration_s - 1e-9)
    items: list[tuple[float, int, int, Tensor]] = []
    for i, time_s in enumerate(frame_times_s.tolist()):
        ids = torch.tensor(timestamp_token_ids(tokenizer, i, config), dtype=torch.long,
                           device=frame_latents.device)
        anchor_embeddings = embed_tokens(ids)
        for token in anchor_embeddings:
            items.append((time_s, 0, len(items), token.unsqueeze(0)))
        items.append((time_s, 1, i, frame_latents[i:i + 1]))
    for i, time_s in enumerate(auxiliary_times_s.tolist()):
        if valid_aux[i]:
            # Stable input order preserves Grid before Subgrid on coordinate ties.
            items.append((time_s, 2, i, auxiliary_latents[i:i + 1]))
    if semantic_latents is not None:
        for i, time_s in enumerate(semantic_times_s.tolist()):
            if 0 <= time_s < config.duration_s:
                frame = round(time_s * config.frame_rate_hz)
                if abs(frame / config.frame_rate_hz - time_s) > 1e-4:
                    raise ValueError("semantic slots must align to exact 50-Hz timestamp anchors")
                items.append((time_s, 3, i, semantic_latents[i:i + 1]))
    items.sort(key=lambda item: (item[0], item[1], item[2]))
    sequence = torch.cat([item[3] for item in items], dim=0)
    return sequence.unsqueeze(0)


def compose_question_embeddings(musical_embeddings: Tensor, question_ids: Tensor,
                                embed_tokens: Callable[[Tensor], Tensor]) -> Tensor:
    """Append chat-template question embeddings after all musical tokens."""
    if musical_embeddings.ndim != 3 or question_ids.ndim not in {1, 2}:
        raise ValueError("expected musical [1,L,H] and question token IDs")
    if question_ids.ndim == 1:
        question_ids = question_ids.unsqueeze(0)
    if question_ids.shape[0] != musical_embeddings.shape[0]:
        raise ValueError("question and musical batches differ")
    q = embed_tokens(question_ids.to(musical_embeddings.device))
    return torch.cat((musical_embeddings.to(q.dtype), q), dim=1)

