"""Masked timestamp musical latent infusion representations."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
from pathlib import Path
from typing import Callable

import torch
from torch import Tensor

from .temporal import (
    AnchorConfig,
    _stable_temporal_concat,
    _validate_temporal_inputs,
    timestamp_token_ids,
)

DEFAULT_PRUNING_MASK_PATH = Path(
    "/home/sogang/jaehoon/BeatLLM/research/timestamp_pruning_20261215/"
    "timestamp_pruning_results_20261215/shared_k1024.pt"
)


@dataclass(frozen=True)
class MaskProvenance:
    source_path: str
    sha256: str
    mode: str
    k: int
    d: int


def load_pruning_mask(path: str | Path = DEFAULT_PRUNING_MASK_PATH) -> tuple[Tensor, MaskProvenance]:
    """Load the saved December 15 timestamp-pruning mask and provenance."""
    p = Path(path)
    payload = torch.load(p, map_location="cpu", weights_only=False)
    mask = payload["mask"].float()
    if mask.ndim != 2 or mask.shape[0] != 1:
        raise ValueError(f"expected [1, D] shared mask, got {tuple(mask.shape)}")
    sha = hashlib.sha256(p.read_bytes()).hexdigest()
    prov = MaskProvenance(
        source_path=str(p),
        sha256=sha,
        mode=str(payload.get("mode", "shared")),
        k=int(payload.get("k", int(mask.sum().item()))),
        d=int(mask.shape[-1]),
    )
    return mask, prov


def make_random_matched_mask(d: int = 4096, k: int = 1024, seed: int = 20261219) -> Tensor:
    """Create a cardinality-matched [1, D] random binary mask."""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    perm = torch.randperm(d, generator=gen)
    mask = torch.zeros(1, d, dtype=torch.float32)
    mask[0, perm[:k]] = 1.0
    return mask


def apply_timestamp_mask(embeds: Tensor, mask: Tensor, norm_policy: str = "match") -> Tensor:
    """Zero removed dimensions and optionally match original per-token L2 norm."""
    m = mask.to(device=embeds.device, dtype=embeds.dtype)
    masked = embeds * m
    if norm_policy == "match":
        orig_norm = embeds.float().norm(dim=-1, keepdim=True)
        masked_norm = masked.float().norm(dim=-1, keepdim=True).clamp_min(1e-8)
        masked = (masked.float() * (orig_norm / masked_norm)).to(embeds.dtype)
    elif norm_policy != "raw":
        raise ValueError(f"unknown norm_policy {norm_policy!r}")
    return masked


def calibrate_residual_to_rms(
    raw_residual: Tensor,
    ref_embeds: Tensor,
    mask: Tensor | None,
    target_rms_ratio: float,
) -> Tensor:
    """Project residual onto (1 - mask) if given and scale per-token RMS to target_rms_ratio * rms(ref)."""
    res = raw_residual.float()
    if mask is not None:
        inv_mask = (1.0 - mask.to(device=res.device, dtype=torch.float32))
        res = res * inv_mask
    if target_rms_ratio <= 0.0:
        return torch.zeros_like(ref_embeds)
    ref_rms = ref_embeds.float().pow(2).mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-8)
    res_rms = res.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-8)
    scaled = res * (target_rms_ratio * ref_rms / res_rms)
    return scaled.to(ref_embeds.dtype)


def timestamp_tokens_and_frame_map(
    frame_count: int,
    tokenizer,
    embed_tokens: Callable[[Tensor], Tensor],
    config: AnchorConfig,
    device: torch.device,
) -> tuple[Tensor, Tensor, Tensor]:
    """Return (anchor_embeddings [M, H], anchor_frame_indices [M], anchor_times [M])."""
    groups = [timestamp_token_ids(tokenizer, frame, config) for frame in range(frame_count)]
    token_ids = [tid for g in groups for tid in g]
    lengths = [len(g) for g in groups]
    token_tensor = torch.tensor(token_ids, dtype=torch.long, device=device)
    embeddings = embed_tokens(token_tensor)
    frame_indices = torch.repeat_interleave(
        torch.arange(frame_count, device=device, dtype=torch.long),
        torch.tensor(lengths, device=device, dtype=torch.long),
    )
    frame_times = frame_indices.to(torch.float64) / config.frame_rate_hz
    return embeddings, frame_indices, frame_times


def build_fused_musical_sequence(
    frame_latents: Tensor,
    frame_times_s: Tensor,
    auxiliary_latents: Tensor,
    auxiliary_times_s: Tensor,
    tokenizer,
    embed_tokens: Callable[[Tensor], Tensor],
    config: AnchorConfig = AnchorConfig(),
    *,
    mask: Tensor | None = None,
    norm_policy: str = "match",
    infuse_music: bool = False,
    remove_musical_tokens: bool = False,
    residual_scale: float | Tensor = 1.0,
    target_rms_ratio: float | None = None,
    noise_residual: Tensor | None = None,
    shuffle_frames_perm: Tensor | None = None,
    zero_timestamp_component: bool = False,
) -> Tensor:
    """Assemble timestamp anchors with optional masking, infusion, and musical-token removal."""
    duration_s, auxiliary_times_s, _ = _validate_temporal_inputs(
        frame_latents, frame_times_s, auxiliary_latents, auxiliary_times_s,
        config, None, None,
    )
    device = frame_latents.device
    anchor_embeds, frame_idx, anchor_times = timestamp_tokens_and_frame_map(
        frame_latents.shape[0], tokenizer, embed_tokens, config, device,
    )

    if zero_timestamp_component:
        ts_part = torch.zeros_like(anchor_embeds)
    elif mask is not None:
        ts_part = apply_timestamp_mask(anchor_embeds, mask, norm_policy=norm_policy)
    else:
        ts_part = anchor_embeds

    if infuse_music:
        if noise_residual is not None:
            raw_res = noise_residual.to(device=device)
        else:
            src_latents = frame_latents
            if shuffle_frames_perm is not None:
                src_latents = src_latents.index_select(0, shuffle_frames_perm.to(device))
            raw_res = src_latents.index_select(0, frame_idx)

        if target_rms_ratio is not None:
            res_part = calibrate_residual_to_rms(raw_res, anchor_embeds, mask, target_rms_ratio)
        else:
            inv_m = (1.0 - mask.to(device=device, dtype=raw_res.dtype)) if mask is not None else 1.0
            res_part = (raw_res * inv_m) * residual_scale
        fused_anchors = ts_part + res_part.to(ts_part.dtype)
    else:
        fused_anchors = ts_part

    if remove_musical_tokens:
        return fused_anchors.unsqueeze(0)

    auxiliary_mask = (auxiliary_times_s >= -1e-6) & (auxiliary_times_s < duration_s - 1e-9)
    frame_times = torch.tensor(
        [i / config.frame_rate_hz for i in range(frame_latents.shape[0])],
        dtype=torch.float64,
        device=device,
    )
    return _stable_temporal_concat(
        [fused_anchors, frame_latents, auxiliary_latents[auxiliary_mask]],
        [anchor_times, frame_times, auxiliary_times_s[auxiliary_mask]],
    )
