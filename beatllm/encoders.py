"""Frozen upstream feature extractors. All coordinates are in seconds."""
from dataclasses import dataclass

import torch
from torch import Tensor, nn


FPS = 50


@dataclass(frozen=True)
class Stream:
    values: Tensor  # [time, channels], valid frames only
    times: Tensor   # [time], relative to the excerpt


def slice_features(streams, start, end):
    """Select full-encoder features in a half-open window and rebase time."""
    return {
        name: Stream(s.values[keep], (s.times[keep] - start).clamp_min(0))
        for name, s in streams.items()
        for keep in [(s.times >= start - 1e-6) & (s.times < end - 1e-6)]
    }


class BeatThisEncoder(nn.Module):
    def __init__(self, checkpoint, device):
        super().__init__()
        from beat_this.inference import load_model

        self.model = load_model(checkpoint, device).requires_grad_(False).eval()
        self.transformer_layers = (len(self.model.transformer_blocks.layers) - 1,)
        self.dimensions = {"transformer": self.model.task_heads.beat_downbeat_lin.in_features}

    @torch.no_grad()
    def forward(self, spect):
        from beat_this.inference import zeropad

        spect = zeropad(spect, left=6, right=6)
        hidden = self.model.transformer_blocks(self.model.frontend(spect[None]))
        hidden = hidden[:, 6:-6][0]
        times = torch.arange(len(hidden), device=hidden.device, dtype=torch.float32) / FPS
        return {"transformer": Stream(hidden, times)}


class ExploreThisEncoder(nn.Module):
    def __init__(self, checkpoint, device, transformer_layers):
        super().__init__()
        from explore_this.inference import load_model

        self.model = load_model(checkpoint, device).requires_grad_(False).eval()
        self.transformer_layers = tuple(transformer_layers)
        transformer_dimension = self.model.transformer_blocks.layers[0][1].linear1.in_features
        self.dimensions = {
            "transformer": transformer_dimension * len(self.transformer_layers),
            "grid": 101,
            "subgrid": 536,
        }

    @torch.no_grad()
    def forward(self, spect):
        from .explore_features import v2_features

        frame_count = len(spect)
        window_size = self.model.grid_block.window_size
        padding = (-frame_count) % window_size
        if padding:
            spect = torch.nn.functional.pad(spect, (0, 0, 0, padding))

        streams = v2_features(self.model, spect[None], self.transformer_layers)
        if padding:
            duration = frame_count / FPS
            streams = {
                name: Stream(stream.values[stream.times < duration], stream.times[stream.times < duration])
                for name, stream in streams.items()
            }
        return streams


def load_encoder(name, checkpoint, device="cuda:0", transformer_layers=None):
    if name == "beat_this":
        return BeatThisEncoder(checkpoint, device)
    if name == "explore_this":
        return ExploreThisEncoder(checkpoint, device, transformer_layers)
    raise ValueError(f"Unknown encoder: {name}")
