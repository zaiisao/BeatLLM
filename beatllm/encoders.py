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
    def __init__(self, checkpoint, device, transformer_layers, include_logits=False):
        super().__init__()
        from beat_this.inference import load_model

        self.model = load_model(checkpoint, device).requires_grad_(False).eval()
        self.transformer_layers = tuple(transformer_layers)
        layer_count = len(self.model.transformer_blocks.layers)
        if not self.transformer_layers or any(
            layer < 0 or layer >= layer_count for layer in self.transformer_layers
        ):
            raise ValueError(f"transformer_layers must select layers from 0 to {layer_count - 1}")
        self.transformer_dimension = self.model.task_heads.beat_downbeat_lin.in_features
        self.dimensions = {
            "transformer": self.transformer_dimension * len(self.transformer_layers)
        }
        if include_logits:
            self.dimensions["logits"] = 2

    @torch.no_grad()
    def forward(self, spect):
        layer_outputs = {}
        handles = []
        for index in self.transformer_layers:
            def capture(module, inputs, output, layer_index=index):
                layer_outputs[layer_index] = output[0] if isinstance(output, tuple) else output
            handles.append(self.model.transformer_blocks.layers[index].register_forward_hook(capture))
        try:
            final_hidden = self.model.transformer_blocks(self.model.frontend(spect[None]))[0]
        finally:
            for handle in handles:
                handle.remove()
        hidden = torch.cat([layer_outputs[index] for index in self.transformer_layers], dim=-1)[0]
        times = torch.arange(len(hidden), device=hidden.device, dtype=torch.float32) / FPS
        streams = {"transformer": Stream(hidden, times)}
        if "logits" in self.dimensions:
            logits = self.model.task_heads(final_hidden)
            streams["logits"] = Stream(torch.stack((logits["beat"][0], logits["downbeat"][0]), -1), times)
        return streams


class ExploreThisEncoder(nn.Module):
    def __init__(self, checkpoint, device, transformer_layers):
        super().__init__()
        from explore_this.inference import load_model

        self.model = load_model(checkpoint, device).requires_grad_(False).eval()
        self.transformer_layers = tuple(transformer_layers)
        block_count = len(self.model.transformer_blocks.layers)
        valid_layers = set(range(block_count)) | {"pre_grid"}
        if not self.transformer_layers or any(layer not in valid_layers for layer in self.transformer_layers):
            raise ValueError(f"transformer_layers must select block indices 0 to {block_count - 1} and/or 'pre_grid'")
        transformer_dimension = self.model.transformer_blocks.layers[0][1].linear1.in_features
        self.transformer_dimension = transformer_dimension
        self.dimensions = {
            "transformer": transformer_dimension * len(self.transformer_layers),
            "grid": 101,
            "subgrid": 536,
        }

    @torch.no_grad()
    def forward(self, spect):
        from .explore_features import v2_features
        return v2_features(self.model, spect[None], self.transformer_layers)


def load_encoder(name, checkpoint, device="cuda:0", include_logits=False,
                 transformer_layers=None):
    if transformer_layers is None:
        raise ValueError("transformer_layers must be specified in encoder configuration")
    if name == "explore_this":
        return ExploreThisEncoder(checkpoint, device, transformer_layers)
    if name == "beat_this":
        return BeatThisEncoder(checkpoint, device, transformer_layers, include_logits)
    raise ValueError(f"Unknown encoder: {name}")
