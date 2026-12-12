"""Same-feature temporal CNN baseline specified by C_001."""
from __future__ import annotations

import math
from typing import Sequence

import torch
from torch import Tensor, nn


def interpolate_by_time(values: Tensor, source_times: Tensor, target_times: Tensor) -> Tensor:
    """Linear time interpolation, clamping values at the crop endpoints.

    `values` has shape [source_steps, channels]; both time vectors are seconds.
    """
    if values.ndim != 2 or source_times.ndim != 1 or target_times.ndim != 1:
        raise ValueError("expected [steps, channels] values and one-dimensional times")
    if values.shape[0] != source_times.numel() or not values.shape[0]:
        raise ValueError("source feature and coordinate lengths must match and be nonempty")
    if torch.any(source_times[1:] < source_times[:-1]) or torch.any(target_times[1:] < target_times[:-1]):
        raise ValueError("source and target coordinates must be chronological")
    if values.shape[0] == 1:
        return values.expand(target_times.numel(), -1)
    right = torch.searchsorted(source_times.contiguous(), target_times.contiguous()).clamp(1, values.shape[0] - 1)
    left = right - 1
    t0, t1 = source_times[left], source_times[right]
    alpha = ((target_times - t0) / (t1 - t0).clamp_min(torch.finfo(values.dtype).eps)).unsqueeze(-1)
    result = values[left] + alpha * (values[right] - values[left])
    result = torch.where((target_times <= source_times[0]).unsqueeze(-1), values[0], result)
    return torch.where((target_times >= source_times[-1]).unsqueeze(-1), values[-1], result)


class C001TemporalDecoder(nn.Module):
    """3,060,475-parameter normalized multistream frame decoder."""

    def __init__(self):
        super().__init__()
        self.transformer_chunk_norms = nn.ModuleList(nn.LayerNorm(256) for _ in range(4))
        self.transformer_norm = nn.LayerNorm(1024)
        self.grid_norm = nn.LayerNorm(101)
        self.subgrid_norm = nn.LayerNorm(536)
        self.conv1 = nn.Conv1d(1661, 192, kernel_size=9, padding=4)
        self.conv2 = nn.Conv1d(192, 192, kernel_size=5, padding=2)
        self.output = nn.Conv1d(192, 1, kernel_size=1)
        self.activation = nn.GELU()

    def forward(self, transformer: Tensor, grid: Tensor, subgrid: Tensor,
                transformer_times: Tensor, grid_times: Tensor,
                subgrid_times: Tensor) -> Tensor:
        """Return logits [batch, 250], preserving the historical feature order."""
        if transformer.ndim != 3 or grid.ndim != 3 or subgrid.ndim != 3:
            raise ValueError("feature tensors must have shape [batch, steps, channels]")
        batch, frames, width = transformer.shape
        if (frames, width) != (250, 1024) or grid.shape[-1] != 101 or subgrid.shape[-1] != 536:
            raise ValueError("C_001 expects Transformer [B,250,1024], Grid [B,G,101], Subgrid [B,S,536]")
        if grid.shape[0] != batch or subgrid.shape[0] != batch:
            raise ValueError("all feature streams must have the same batch size")
        if transformer_times.ndim == 1:
            transformer_times = transformer_times.unsqueeze(0).expand(batch, -1)
        if grid_times.ndim == 1:
            grid_times = grid_times.unsqueeze(0).expand(batch, -1)
        if subgrid_times.ndim == 1:
            subgrid_times = subgrid_times.unsqueeze(0).expand(batch, -1)
        if (transformer_times.shape != transformer.shape[:2] or
                grid_times.shape != grid.shape[:2] or subgrid_times.shape != subgrid.shape[:2]):
            raise ValueError("each stream's coordinate tensor must match its time and batch dimensions")

        transformer = torch.cat([
            norm(chunk) for norm, chunk in zip(
                self.transformer_chunk_norms, transformer.split(256, dim=-1))
        ], dim=-1)
        transformer = self.transformer_norm(transformer)
        grid = self.grid_norm(grid)
        subgrid = self.subgrid_norm(subgrid)

        grid_at_frames = torch.stack([
            interpolate_by_time(grid[i], grid_times[i], transformer_times[i])
            for i in range(batch)
        ])
        subgrid_at_frames = torch.stack([
            interpolate_by_time(subgrid[i], subgrid_times[i], transformer_times[i])
            for i in range(batch)
        ])
        fused = torch.cat((transformer, grid_at_frames, subgrid_at_frames), dim=-1)
        hidden = self.activation(self.conv1(fused.transpose(1, 2)))
        hidden = self.activation(self.conv2(hidden))
        return self.output(hidden).squeeze(1)


def decode_logits(logits: Tensor, *, threshold: float = 0.5,
                  min_gap_frames: int = 12) -> list[list[int]]:
    """Threshold logits, then greedily retain the stronger event within 12 frames."""
    if not 0 < threshold < 1 or min_gap_frames < 1:
        raise ValueError("invalid threshold or refractory gap")
    boundary = math.log(threshold / (1 - threshold))
    rows = logits.detach().cpu()
    decoded = []
    for row in rows:
        candidates = torch.nonzero(row >= boundary, as_tuple=False).flatten().tolist()
        candidates.sort(key=lambda frame: (-float(row[frame]), frame))
        kept = []
        for frame in candidates:
            if all(abs(frame - prior) >= min_gap_frames for prior in kept):
                kept.append(frame)
        decoded.append(sorted(kept))
    return decoded


def parameter_count(model: nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
