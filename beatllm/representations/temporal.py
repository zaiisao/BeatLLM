"""Temporal layouts for musical tokens and native timestamp anchors."""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Callable

import torch
from torch import Tensor


@dataclass(frozen=True)
class AnchorConfig:
    frame_rate_hz: float = 50.0
    decimals: int = 2
    coordinate_version: str = "v2_crop_relative"

    def validate(self) -> None:
        if self.frame_rate_hz <= 0 or self.decimals < 0:
            raise ValueError("invalid timestamp-anchor configuration")
        if self.coordinate_version not in {
            "v2_crop_relative",
            "legacy_record_absolute",
            "legacy_v2_auxiliary_coordinates",
        }:
            raise ValueError(f"unsupported coordinate version {self.coordinate_version!r}")


def timestamp_text(frame: int, config: AnchorConfig) -> str:
    return f"{frame / config.frame_rate_hz:.{config.decimals}f}:"


@lru_cache(maxsize=32768)
def _cached_timestamp_ids(tokenizer, frame: int, frame_rate_hz: float,
                          decimals: int) -> tuple[int, ...]:
    text = f"{frame / frame_rate_hz:.{decimals}f}:"
    return tuple(tokenizer(text, add_special_tokens=False)["input_ids"])


def timestamp_token_ids(tokenizer, frame: int, config: AnchorConfig) -> list[int]:
    """Return cached native-tokenizer IDs for one frame timestamp."""
    try:
        hash(tokenizer)
    except TypeError:
        return tokenizer(timestamp_text(frame, config), add_special_tokens=False)["input_ids"]
    try:
        return list(_cached_timestamp_ids(tokenizer, frame, config.frame_rate_hz,
                                          config.decimals))
    except TypeError:
        # A custom cache key can still reject unusual tokenizer equality methods.
        return tokenizer(timestamp_text(frame, config), add_special_tokens=False)["input_ids"]


def _validate_temporal_inputs(
    frame_latents: Tensor,
    frame_times_s: Tensor,
    auxiliary_latents: Tensor,
    auxiliary_times_s: Tensor,
    config: AnchorConfig,
    semantic_latents: Tensor | None,
    semantic_times_s: Tensor | None,
) -> tuple[float, Tensor, Tensor | None]:
    config.validate()
    if frame_latents.ndim != 2 or auxiliary_latents.ndim != 2:
        raise ValueError("latents must be [N,H] for one excerpt")
    if frame_latents.shape[-1] != auxiliary_latents.shape[-1]:
        raise ValueError("frame and auxiliary latent widths differ")
    if frame_times_s.ndim != 1 or frame_times_s.numel() != frame_latents.shape[0]:
        raise ValueError("frame times must match frame latents")
    if auxiliary_times_s.ndim != 1 or auxiliary_times_s.numel() != auxiliary_latents.shape[0]:
        raise ValueError("auxiliary times must match auxiliary latents")
    if frame_latents.shape[0] == 0:
        raise ValueError("an excerpt must contain at least one frame latent")

    expected_times = torch.tensor(
        [i / config.frame_rate_hz for i in range(frame_latents.shape[0])],
        dtype=frame_times_s.dtype,
        device=frame_times_s.device,
    )
    if not torch.allclose(frame_times_s, expected_times, atol=1e-5, rtol=0):
        raise ValueError("frame coordinates must agree with the configured crop frame rate")
    duration_s = frame_latents.shape[0] / config.frame_rate_hz

    if semantic_latents is None:
        if semantic_times_s is not None:
            raise ValueError("semantic times were supplied without semantic latents")
    else:
        if semantic_times_s is None or semantic_latents.ndim != 2 or semantic_times_s.ndim != 1:
            raise ValueError("semantic latents and one-dimensional times must be supplied together")
        if (semantic_times_s.numel() != semantic_latents.shape[0] or
                semantic_latents.shape[-1] != frame_latents.shape[-1]):
            raise ValueError("semantic positions and embedding widths do not align")
    return duration_s, auxiliary_times_s, semantic_times_s


def _semantic_mask(semantic_times_s: Tensor | None, duration_s: float,
                   frame_rate_hz: float) -> Tensor | None:
    if semantic_times_s is None:
        return None
    times = semantic_times_s.to(torch.float64)
    mask = (times >= 0) & (times < duration_s)
    aligned_frames = torch.round(times[mask] * frame_rate_hz)
    if torch.any((aligned_frames / frame_rate_hz - times[mask]).abs() > 1e-4):
        raise ValueError("semantic slots must align to exact timestamp anchors")
    return mask


def _timestamp_embeddings(frame_count: int, tokenizer, embed_tokens: Callable[[Tensor], Tensor],
                          config: AnchorConfig, device: torch.device,
                          neutral_anchor_token_id: int | None) -> tuple[Tensor, Tensor]:
    groups = [timestamp_token_ids(tokenizer, frame, config) for frame in range(frame_count)]
    token_ids = [token_id for group in groups for token_id in group]
    token_tensor = torch.tensor(token_ids, dtype=torch.long, device=device)
    if neutral_anchor_token_id is not None:
        token_tensor.fill_(neutral_anchor_token_id)
    embeddings = embed_tokens(token_tensor)
    frame_indices = torch.repeat_interleave(
        torch.arange(frame_count, device=device),
        torch.tensor([len(group) for group in groups], dtype=torch.long, device=device),
    )
    frame_coordinates = torch.tensor(
        [i / config.frame_rate_hz for i in range(frame_count)],
        dtype=torch.float64,
        device=device,
    )
    return embeddings, frame_coordinates.index_select(0, frame_indices)


def _stable_temporal_concat(content_groups: list[Tensor],
                            coordinate_groups: list[Tensor]) -> Tensor:
    """Sort by time while retaining each group's historical tie priority."""
    content = torch.cat(content_groups, dim=0)
    coordinates = torch.cat([times.to(dtype=torch.float64) for times in coordinate_groups])
    order = torch.argsort(coordinates, stable=True)
    return content.index_select(0, order).unsqueeze(0)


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
    neutral_anchor_token_id: int | None = None,
) -> Tensor:
    """Assemble native timestamp anchors, frame latents, and auxiliary tokens.

    Both timestamp tokens and frame latents receive the Python coordinate
    ``i / frame_rate_hz``.  Their distinct tie priority keeps timestamp tokens
    before the frame latent; Grid, Subgrid, then semantic tokens follow.  Stable
    sorting preserves the original float32 auxiliary coordinate values.
    """
    duration_s, auxiliary_times_s, semantic_times_s = _validate_temporal_inputs(
        frame_latents, frame_times_s, auxiliary_latents, auxiliary_times_s,
        config, semantic_latents, semantic_times_s,
    )
    auxiliary_coordinates = auxiliary_times_s
    if config.coordinate_version == "legacy_v2_auxiliary_coordinates":
        if auxiliary_latents.shape[0] > frame_times_s.shape[0]:
            raise ValueError("legacy V2 coordinates only support fewer auxiliary than frame latents")
        auxiliary_coordinates = frame_times_s[:auxiliary_latents.shape[0]]

    # Preserve the historical -1e-6 tolerance and strict duration margin.
    # Preserve the anchored path's historical tensor-dtype boundary tests.
    auxiliary_mask = ((auxiliary_coordinates >= -1e-6) &
                      (auxiliary_coordinates < duration_s - 1e-9))
    semantic_mask = _semantic_mask(semantic_times_s, duration_s, config.frame_rate_hz)
    anchor_embeddings, anchor_times = _timestamp_embeddings(
        frame_latents.shape[0], tokenizer, embed_tokens, config,
        frame_latents.device, neutral_anchor_token_id,
    )
    frame_times = torch.tensor(
        [i / config.frame_rate_hz for i in range(frame_latents.shape[0])],
        dtype=torch.float64,
        device=frame_latents.device,
    )
    content_groups = [anchor_embeddings, frame_latents]
    coordinate_groups = [anchor_times, frame_times]

    content_groups.append(auxiliary_latents[auxiliary_mask])
    coordinate_groups.append(auxiliary_coordinates[auxiliary_mask])
    if semantic_latents is not None:
        content_groups.append(semantic_latents[semantic_mask])
        coordinate_groups.append(semantic_times_s[semantic_mask])
    return _stable_temporal_concat(content_groups, coordinate_groups)


def chronological_latents_only(
    frame_latents: Tensor,
    frame_times_s: Tensor,
    auxiliary_latents: Tensor,
    auxiliary_times_s: Tensor,
    config: AnchorConfig = AnchorConfig(),
    semantic_latents: Tensor | None = None,
    semantic_times_s: Tensor | None = None,
) -> Tensor:
    """Chronologically order projected content tokens without text anchors."""
    duration_s, auxiliary_times_s, semantic_times_s = _validate_temporal_inputs(
        frame_latents, frame_times_s, auxiliary_latents, auxiliary_times_s,
        config, semantic_latents, semantic_times_s,
    )
    auxiliary_for_bounds = auxiliary_times_s.to(torch.float64)
    auxiliary_mask = (auxiliary_for_bounds >= 0) & (auxiliary_for_bounds < duration_s)
    semantic_mask = _semantic_mask(semantic_times_s, duration_s, config.frame_rate_hz)
    content_groups = [frame_latents, auxiliary_latents[auxiliary_mask]]
    coordinate_groups = [frame_times_s, auxiliary_times_s[auxiliary_mask]]
    if semantic_latents is not None:
        content_groups.append(semantic_latents[semantic_mask])
        coordinate_groups.append(semantic_times_s[semantic_mask])
    return _stable_temporal_concat(content_groups, coordinate_groups)


def compose_question_embeddings(musical_embeddings: Tensor, question_ids: Tensor,
                                embed_tokens: Callable[[Tensor], Tensor]) -> Tensor:
    """Append chat-template question embeddings after all musical tokens."""
    if musical_embeddings.ndim != 3 or question_ids.ndim not in {1, 2}:
        raise ValueError("expected musical [1,L,H] and question token IDs")
    if question_ids.ndim == 1:
        question_ids = question_ids.unsqueeze(0)
    if question_ids.shape[0] != musical_embeddings.shape[0]:
        raise ValueError("question and musical batches differ")
    question_embeddings = embed_tokens(question_ids.to(musical_embeddings.device))
    return torch.cat((musical_embeddings.to(question_embeddings.dtype), question_embeddings), dim=1)


def compose_question_first_embeddings(
    musical_embeddings: Tensor,
    prefix_ids: Tensor,
    suffix_ids: Tensor,
    embed_tokens: Callable[[Tensor], Tensor],
) -> Tensor:
    """Place user question embeddings before musical tokens inside the chat template."""
    if musical_embeddings.ndim != 3:
        raise ValueError("expected musical [1,L,H]")
    if prefix_ids.ndim == 1:
        prefix_ids = prefix_ids.unsqueeze(0)
    if suffix_ids.ndim == 1:
        suffix_ids = suffix_ids.unsqueeze(0)
    prefix_embeds = embed_tokens(prefix_ids.to(musical_embeddings.device))
    suffix_embeds = embed_tokens(suffix_ids.to(musical_embeddings.device))
    return torch.cat(
        (prefix_embeds, musical_embeddings.to(prefix_embeds.dtype), suffix_embeds),
        dim=1,
    )
