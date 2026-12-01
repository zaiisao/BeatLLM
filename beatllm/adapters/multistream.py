"""Checkpoint-compatible V2 full-resolution multistream adapter."""
from __future__ import annotations

import torch
from torch import Tensor, nn


class FullResolutionRhythmAdapter(nn.Module):
    """Historical 3,139,066-parameter V2 adapter.

    The module names and tensor shapes intentionally match the existing
    `FullResolutionRhythmAdapter` state dict. Inputs are Transformer, Grid,
    Subgrid streams with independent temporal coordinates. Output tokens remain
    grouped in that stream order; the anchor representation handles temporal
    interleaving after projection.
    """

    def __init__(self, transformer_dim: int = 1024, grid_dim: int = 101,
                 subgrid_dim: int = 536, llm_dim: int = 4096, width: int = 256,
                 heads: int = 8, layers: int = 2, max_frames: int = 2000):
        super().__init__()
        if transformer_dim % 4:
            raise ValueError("transformer_dim must contain four equal upstream feature chunks")
        self.width = width
        self.transformer_layer_dim = transformer_dim // 4
        self.transformer_layer_norms = nn.ModuleList(
            nn.LayerNorm(self.transformer_layer_dim) for _ in range(4))
        self.transformer_proj = nn.Sequential(
            nn.LayerNorm(transformer_dim), nn.Linear(transformer_dim, width),
        )
        self.grid_proj = nn.Sequential(nn.LayerNorm(grid_dim), nn.Linear(grid_dim, width))
        self.subgrid_proj = nn.Sequential(nn.LayerNorm(subgrid_dim), nn.Linear(subgrid_dim, width))

        self.stream_embedding = nn.Embedding(3, width)
        self.time_projection = nn.Sequential(nn.Linear(32, width), nn.GELU(), nn.Linear(width, width))

        block = nn.TransformerEncoderLayer(width, heads, width * 4, batch_first=True,
                                           norm_first=True, activation="gelu")
        self.context = nn.TransformerEncoder(block, layers, enable_nested_tensor=False)
        self.output = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, llm_dim))
        self.max_frames = max_frames

    def forward(self, transformer: Tensor, grid: Tensor, subgrid: Tensor,
                transformer_times: Tensor, grid_times: Tensor, subgrid_times: Tensor,
                subgrid_mask: Tensor | None = None) -> tuple[Tensor, Tensor, Tensor]:
        streams = [transformer, grid, subgrid]
        times = [transformer_times, grid_times, subgrid_times]
        projections = [self.transformer_proj, self.grid_proj, self.subgrid_proj]
        outputs, coords, masks = [], [], []
        for stream_index, (features, timestamps, projection) in enumerate(
            zip(streams, times, projections)
        ):
            if stream_index == 0:
                chunks = features.split(self.transformer_layer_dim, dim=-1)
                if len(chunks) != 4:
                    raise RuntimeError(f"expected four transformer chunks, got {len(chunks)}")
                features = torch.cat([
                    norm(chunk)
                    for norm, chunk in zip(self.transformer_layer_norms, chunks)
                ], dim=-1)

            features = projection(features) + self.stream_embedding.weight[stream_index]
            timestamps = timestamps.to(device=features.device, dtype=features.dtype)
            if timestamps.ndim == 1:
                timestamps = timestamps.unsqueeze(0).expand(features.shape[0], -1)
            if timestamps.shape != features.shape[:2]:
                raise ValueError(f"stream {stream_index}: timestamps do not match features")

            frequencies = torch.exp(torch.linspace(
                0, -8, 16, device=features.device, dtype=features.dtype,
            ))
            phase = timestamps.unsqueeze(-1) * frequencies * (2.0 * torch.pi)
            time_encoding = torch.cat((phase.sin(), phase.cos()), dim=-1)
            features = features + self.time_projection(time_encoding)

            outputs.append(features)
            coords.append(timestamps)
            if stream_index == 2 and subgrid_mask is not None:
                masks.append(subgrid_mask.bool())
            else:
                masks.append(torch.ones(
                    features.shape[:2], dtype=torch.bool, device=features.device,
                ))

        features = torch.cat(outputs, dim=1)
        valid = torch.cat(masks, dim=1)
        contextual = self.context(features, src_key_padding_mask=~valid)
        return self.output(contextual), torch.cat(coords, dim=1), valid


def adapter_parameter_count(adapter: nn.Module) -> int:
    return sum(parameter.numel() for parameter in adapter.parameters() if parameter.requires_grad)

