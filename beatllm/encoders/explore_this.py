"""Frozen Explore This integration with V1 and corrected V2 features.

Explore This itself lives in a pinned upstream submodule. This module only
contains the feature hooks and adapter-facing transformations required by the
historical BeatLLM experiments.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import sys
import inspect
from typing import Literal

import torch
from torch import Tensor, nn

from .base import FeatureStream, MusicalFeatures


@dataclass
class ExploreThisStreams:
    transformer_layers: Tensor
    pre_grid: Tensor
    grid_features: Tensor
    grid_head_features: Tensor
    grid_probabilities: Tensor
    grid_frequencies_hz: Tensor
    grid_phase_sincos: Tensor
    grid_times_s: Tensor
    subgrid_hidden: Tensor
    subgrid_logits: Tensor
    subgrid_probabilities: Tensor
    subgrid_mask: Tensor
    beat_frequency_hz: Tensor
    beat_frequency_log_derivative: Tensor
    derivative_reliable: Tensor


_UPSTREAM_ROOT: Path | None = None


def _upstream_import_path(path: Path | None = None) -> None:
    global _UPSTREAM_ROOT
    default_root = Path(__file__).resolve().parents[2] / "external" / "explore-this"
    root = path or _UPSTREAM_ROOT or default_root
    if not (root / "explore_this").is_dir():
        if _UPSTREAM_ROOT is not None and str(_UPSTREAM_ROOT) in sys.path:
            return
        raise FileNotFoundError(f"Explore This submodule not initialized at {root}")
    _UPSTREAM_ROOT = root
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))


def load_explore_this(checkpoint: str | Path, device: str | torch.device = "cpu",
                      source_root: str | Path | None = None):
    """Load an official Lightning checkpoint without altering its state."""
    _upstream_import_path(Path(source_root) if source_root else None)
    from explore_this.model.beat_tracker import ExploreThis

    ckpt = torch.load(checkpoint, map_location="cpu", weights_only=False)
    h = ckpt["hyper_parameters"]
    keys = ("spect_dim", "transformer_dim", "ff_mult", "n_layers", "head_dim",
            "stem_dim", "dropout", "partial_transformers", "grid_window_size",
            "grid_min_freq", "grid_bins_per_octave", "grid_pred_prob_spread",
            "grid_half_crossfade_frames", "subgrid_transformer_layers",
            "max_subgrid_meter", "max_subgrid_downbeat_meter")
    parameters = inspect.signature(ExploreThis).parameters
    kwargs = {key: h[key] if key in h else parameters[key].default for key in keys}
    missing = [key for key, value in kwargs.items()
               if value is inspect.Parameter.empty]
    if missing:
        raise ValueError(f"checkpoint lacks required Explore This architecture settings: {missing}")
    model = ExploreThis(**kwargs).eval()
    state = {key.removeprefix("model."): value for key, value in ckpt["state_dict"].items()
             if key.startswith("model.")}
    model.load_state_dict(state, strict=True)
    model.requires_grad_(False)
    model.to(device)
    return model, ckpt


def _v1_beat_features(model, grid_features: Tensor, subgrid_probabilities: Tensor,
                      subgrid_mask: Tensor, frame_rate_hz: float):
    """Historical V1 derivation; retained only for legacy checkpoint replay."""
    batch, windows, bins, _ = grid_features.shape
    device, dtype = grid_features.device, grid_features.dtype
    gp = torch.softmax(grid_features[..., 0], dim=-1)
    adjustment = 1.0 + torch.sigmoid(grid_features[..., 1]) * (model.grid_processor.bin_size - 1)
    base = model.grid_processor.bin_minimums.to(device=device, dtype=dtype)
    ftatum = base[None, None, :] * adjustment * frame_rate_hz
    log_ftatum = (gp * ftatum.clamp_min(1e-8).log()).sum(-1)
    from explore_this.model.grid_space_embedding import get_state
    state = get_state(torch.arange(subgrid_probabilities.shape[-1], device=device))
    meter = state[:, 0].to(subgrid_probabilities.dtype)
    pmeter = torch.stack([subgrid_probabilities[..., meter == m].sum(-1)
                          for m in range(1, int(meter.max().item()) + 1)], dim=-1)
    grid_t = (torch.arange(windows, device=device, dtype=dtype) * model.grid_processor.window_size
              + model.grid_processor.window_size / 2) / frame_rate_hz
    frame_t = torch.arange(subgrid_probabilities.shape[1], device=device, dtype=dtype) / frame_rate_hz
    dist = (frame_t[None, :, None] - grid_t[None, None, :]).abs()
    dist = dist.masked_fill(~subgrid_mask.bool()[:, :, None], float("inf"))
    nearest = dist.argmin(1)
    pmeter_w = pmeter.gather(1, nearest[..., None].expand(-1, -1, pmeter.shape[-1]))
    valid = subgrid_mask.bool().gather(1, nearest)
    meter_values = torch.arange(1, pmeter.shape[-1] + 1, device=device, dtype=dtype)
    log_meter = (pmeter_w * meter_values.log()).sum(-1)
    fbeat_log = log_ftatum - log_meter
    fbeat = fbeat_log.exp()
    dt = model.grid_processor.window_size / frame_rate_hz
    derivative = torch.zeros_like(fbeat_log)
    if windows > 1:
        derivative[:, 0] = (fbeat_log[:, 1] - fbeat_log[:, 0]) / dt
        derivative[:, -1] = (fbeat_log[:, -1] - fbeat_log[:, -2]) / dt
    if windows > 2:
        derivative[:, 1:-1] = (fbeat_log[:, 2:] - fbeat_log[:, :-2]) / (2 * dt)
    h = -(pmeter_w.clamp_min(1e-8).log() * pmeter_w).sum(-1)
    reliable = valid & (pmeter_w.max(-1).values >= 0.55) & (h <= 0.9)
    switch = pmeter_w.argmax(-1)[:, 1:] != pmeter_w.argmax(-1)[:, :-1]
    unsupported = switch & ((log_ftatum[:, 1:] - log_ftatum[:, :-1]
                             - (log_meter[:, 1:] - log_meter[:, :-1])).abs() > 0.18)
    reliable[:, 1:] &= ~unsupported
    reliable[:, :-1] &= ~unsupported
    return fbeat, derivative, reliable, gp, ftatum, grid_t


def decode_joint_components(device: torch.device, dtype: torch.dtype = torch.float32,
                            beat_meter_max: int = 4, downbeat_meter_max: int = 7):
    """Decode the upstream rectangular state index into component states."""
    _upstream_import_path()
    from explore_this.model.grid_space_embedding import get_state, space_size
    beat_space = space_size(beat_meter_max)
    n = beat_space * space_size(downbeat_meter_max)
    combined = torch.arange(n, device=device)
    db_index = torch.div(combined, beat_space, rounding_mode="floor")
    beat_index = combined - db_index * beat_space
    beat = get_state(beat_index)
    downbeat = get_state(db_index)
    return {"beat_index": beat_index, "downbeat_index": db_index,
            "beat_meter": beat[:, 0], "beat_phase": beat[:, 1],
            "downbeat_meter": downbeat[:, 0], "downbeat_phase": downbeat[:, 1]}


def marginalize_joint(probabilities: Tensor, beat_meter_max: int = 4,
                      downbeat_meter_max: int = 7):
    """Return normalized marginals over beat/downbeat state and meter."""
    states = decode_joint_components(probabilities.device, probabilities.dtype,
                                     beat_meter_max, downbeat_meter_max)
    beat_space = beat_meter_max * (beat_meter_max + 1) // 2
    downbeat_space = downbeat_meter_max * (downbeat_meter_max + 1) // 2
    p_beat_state = torch.stack([probabilities[..., states["beat_index"] == i].sum(-1)
                                for i in range(beat_space)], -1)
    p_downbeat_state = torch.stack([probabilities[..., states["downbeat_index"] == i].sum(-1)
                                    for i in range(downbeat_space)], -1)
    p_beat_meter = torch.stack([probabilities[..., states["beat_meter"] == m].sum(-1)
                                for m in range(1, beat_meter_max + 1)], -1)
    p_downbeat_meter = torch.stack([probabilities[..., states["downbeat_meter"] == m].sum(-1)
                                    for m in range(1, downbeat_meter_max + 1)], -1)
    return p_beat_state, p_downbeat_state, p_beat_meter, p_downbeat_meter


def _v2_beat_features(grid_probabilities: Tensor, grid_frequencies_hz: Tensor,
                      joint_probabilities: Tensor, grid_times_s: Tensor,
                      subgrid_times_s: Tensor, subgrid_mask: Tensor):
    """Corrected V2 factorized beat-Hz, derivative, and reliability features."""
    device, dtype = grid_probabilities.device, grid_probabilities.dtype
    gp = grid_probabilities / grid_probabilities.sum(-1, keepdim=True).clamp_min(1e-12)
    pj = joint_probabilities / joint_probabilities.sum(-1, keepdim=True).clamp_min(1e-12)
    _, _, pbeatmeter, _ = marginalize_joint(pj)
    if grid_times_s.ndim == 1:
        grid_times_s = grid_times_s.unsqueeze(0).expand(grid_probabilities.shape[0], -1)
    if subgrid_times_s.ndim == 1:
        subgrid_times_s = subgrid_times_s.unsqueeze(0).expand(joint_probabilities.shape[0], -1)
    delta = (grid_times_s[:, :, None] - subgrid_times_s[:, None, :]).abs()
    delta = delta.masked_fill(~subgrid_mask[:, None, :].bool(), float("inf"))
    nearest = delta.argmin(-1)
    valid = subgrid_mask.bool().any(-1, keepdim=True).expand(-1, grid_times_s.shape[1])
    pbeat = pbeatmeter.gather(1, nearest[..., None].expand(-1, -1, pbeatmeter.shape[-1]))
    pbeat = pbeat / pbeat.sum(-1, keepdim=True).clamp_min(1e-12)
    meter_values = torch.arange(1, pbeat.shape[-1] + 1, device=device, dtype=dtype)
    log_tbeat = (pbeat * meter_values.log()).sum(-1)
    log_ftatum = (gp * grid_frequencies_hz.clamp_min(1e-8).log()).sum(-1)
    log_fbeat = log_ftatum - log_tbeat
    fbeat = log_fbeat.exp()
    derivative = torch.zeros_like(log_fbeat)
    for b in range(log_fbeat.shape[0]):
        for i in range(log_fbeat.shape[1]):
            if not valid[b, i]:
                continue
            left = i - 1 if i > 0 and valid[b, i - 1] else None
            right = i + 1 if i + 1 < log_fbeat.shape[1] and valid[b, i + 1] else None
            if left is not None and right is not None:
                derivative[b, i] = (log_fbeat[b, right] - log_fbeat[b, left]) / (
                    grid_times_s[b, right] - grid_times_s[b, left]).clamp_min(1e-8)
            elif right is not None:
                derivative[b, i] = (log_fbeat[b, right] - log_fbeat[b, i]) / (
                    grid_times_s[b, right] - grid_times_s[b, i]).clamp_min(1e-8)
            elif left is not None:
                derivative[b, i] = (log_fbeat[b, i] - log_fbeat[b, left]) / (
                    grid_times_s[b, i] - grid_times_s[b, left]).clamp_min(1e-8)
    h_grid = -(gp.clamp_min(1e-12).log() * gp).sum(-1)
    h_meter = -(pbeat.clamp_min(1e-12).log() * pbeat).sum(-1)
    c_grid = (1 - h_grid / torch.log(torch.tensor(float(gp.shape[-1]), device=device, dtype=dtype))).clamp(0, 1)
    c_meter = (1 - h_meter / torch.log(torch.tensor(float(pbeat.shape[-1]), device=device, dtype=dtype))).clamp(0, 1)
    reliability = torch.sqrt(c_grid * c_meter) * valid.to(dtype)
    meter_map = pbeat.argmax(-1)
    if log_fbeat.shape[1] > 1:
        switch = meter_map[:, 1:] != meter_map[:, :-1]
        grid_delta = log_ftatum[:, 1:] - log_ftatum[:, :-1]
        meter_delta = log_tbeat[:, 1:] - log_tbeat[:, :-1]
        unsupported = switch & ((grid_delta - meter_delta).abs() > 0.18)
        reliability[:, 1:] *= (~unsupported).to(dtype)
        reliability[:, :-1] *= (~unsupported).to(dtype)
    derivative = torch.where(valid, derivative, torch.zeros_like(derivative))
    return fbeat, derivative, reliability


@torch.inference_mode()
def _forward_with_intermediates(model: nn.Module, spectrogram: Tensor):
    """Run upstream stages once and capture outputs consumed by BeatLLM."""
    captured: dict[str, object] = {"transformer_layers": [None] * len(model.transformer_blocks.layers)}
    handles = []

    for index, layer in enumerate(model.transformer_blocks.layers):
        def capture_residual(_module, inputs, output, index=index):
            captured["transformer_layers"][index] = output + inputs[0]

        handles.append(layer[1].register_forward_hook(capture_residual))

    def capture(name):
        def hook(_module, _inputs, output):
            captured[name] = output
        return hook

    handles.extend((
        model.transformer_blocks.register_forward_hook(capture("pre_grid")),
        model.grid_block.layers[2].register_forward_hook(capture("grid_head_features")),
        model.grid_block.layers[-1].register_forward_hook(capture("grid")),
        model.subgrid_block.transformer.register_forward_hook(capture("subgrid_hidden")),
        model.subgrid_block.final_projection.register_forward_hook(capture("subgrid_logits")),
    ))
    try:
        # These are the exact stages called by ExploreThis.forward. Calling
        # them directly keeps the needed native activation without building a
        # second, larger ModelOutput wrapper that repeats references to outputs.
        pre_grid = model.pre_grid_forward(spectrogram)
        grid = model.grid_forward(pre_grid)
        subgrid = model.subgrid_forward(pre_grid, grid)
    finally:
        for handle in handles:
            handle.remove()

    captured["transformer_layers"] = torch.cat(captured["transformer_layers"], dim=-1)
    captured["native_beat_activation"] = subgrid.b_activation
    return captured


@torch.inference_mode()
def extract_streams(model: nn.Module, spectrogram: Tensor, frame_rate_hz: float = 50.0,
                    version: Literal["v1", "v2"] = "v2", *,
                    intermediates=None) -> ExploreThisStreams:
    """Extract historical V1/V2 features from a single upstream forward pass."""
    if intermediates is None:
        intermediates = _forward_with_intermediates(model, spectrogram)
    layers = intermediates["transformer_layers"]
    pre_grid = intermediates["pre_grid"]
    grid_head_features = intermediates["grid_head_features"]
    grid = intermediates["grid"]
    subgrid_hidden = intermediates["subgrid_hidden"]
    subgrid_logits = intermediates["subgrid_logits"]
    full_grid = torch.cat((grid.mask[..., None].float(), grid.waves), dim=-1)
    subgrid_probabilities = torch.softmax(subgrid_logits, dim=-1)
    grid_times = (torch.arange(grid.features.shape[1], device=spectrogram.device,
                               dtype=pre_grid.dtype) * model.grid_processor.window_size
                  + model.grid_processor.window_size / 2) / frame_rate_hz
    subgrid_times = torch.arange(subgrid_probabilities.shape[1], device=spectrogram.device,
                                 dtype=pre_grid.dtype) / frame_rate_hz
    phase = grid.features[..., 2] * (2.0 * torch.pi)
    phase_sincos = torch.stack((phase.sin(), phase.cos()), dim=-1)
    if version == "v1":
        fbeat, derivative, reliable, gp, ftatum, grid_times = _v1_beat_features(
            model, grid.features, subgrid_probabilities, grid.mask, frame_rate_hz)
    elif version == "v2":
        gp = torch.softmax(grid.features[..., 0], dim=-1)
        adjustment = 1.0 + torch.sigmoid(grid.features[..., 1]) * (model.grid_processor.bin_size - 1)
        base = model.grid_processor.bin_minimums.to(device=grid.features.device, dtype=grid.features.dtype)
        ftatum = base[None, None, :] * adjustment * frame_rate_hz
        fbeat, derivative, reliable = _v2_beat_features(
            gp, ftatum, subgrid_probabilities, grid_times, subgrid_times, grid.mask)
    else:
        raise ValueError(f"unknown Explore This representation version {version!r}")
    return ExploreThisStreams(layers, pre_grid, grid.features, grid_head_features, gp,
                              ftatum, phase_sincos, grid_times.unsqueeze(0).expand(spectrogram.shape[0], -1),
                              subgrid_hidden, subgrid_logits, subgrid_probabilities, grid.mask,
                              fbeat, derivative, reliable)


def make_full_resolution_inputs(streams: ExploreThisStreams, frame_rate_hz: float = 50.0):
    """Construct the exact historical Transformer/Grid/Subgrid adapter inputs."""
    grid_prob = streams.grid_probabilities
    log_frequency = streams.grid_frequencies_hz.clamp_min(1e-6).log()
    bfeat = torch.stack((streams.beat_frequency_hz.clamp_min(1e-6).log(),
                         streams.beat_frequency_log_derivative,
                         streams.derivative_reliable.to(grid_prob.dtype)), dim=-1)
    grid = torch.cat((streams.grid_head_features, grid_prob, log_frequency,
                      streams.grid_phase_sincos.flatten(-2), bfeat), dim=-1)
    subgrid = torch.cat((streams.subgrid_probabilities, streams.subgrid_hidden), dim=-1)
    batch, frames = streams.pre_grid.shape[:2]
    frame_times = torch.arange(frames, device=streams.pre_grid.device,
                               dtype=streams.pre_grid.dtype) / frame_rate_hz
    frame_times = frame_times.unsqueeze(0).expand(batch, -1)
    transformer = torch.cat((streams.transformer_layers, streams.pre_grid), dim=-1)
    return (transformer, grid, subgrid, frame_times, streams.grid_times_s,
            frame_times, streams.subgrid_mask.bool())


class ExploreThisEncoder:
    """Thin wrapper for frozen Explore This spectrogram features."""

    def __init__(self, checkpoint: str | Path, device: str | torch.device = "cpu",
                 feature_version: Literal["v1", "v2"] = "v2",
                 upstream_root: str | Path | None = None):
        self.model, self.checkpoint = load_explore_this(checkpoint, device, upstream_root)
        self.device = torch.device(device)
        self.feature_version = feature_version

    @torch.inference_mode()
    def extract(self, log_mel: Tensor, frame_rate_hz: float = 50.0) -> MusicalFeatures:
        if log_mel.ndim == 2:
            log_mel = log_mel.unsqueeze(0)
        if log_mel.ndim != 3 or log_mel.shape[-1] != 128:
            raise ValueError("expected log-mel spectrogram [B,T,128]")
        log_mel = log_mel.to(self.device)
        intermediates = _forward_with_intermediates(self.model, log_mel)
        streams = extract_streams(
            self.model, log_mel, frame_rate_hz, self.feature_version,
            intermediates=intermediates,
        )
        transformer, grid, subgrid, ft, gt, st, subgrid_mask = make_full_resolution_inputs(streams, frame_rate_hz)
        features = MusicalFeatures({
            "transformer": FeatureStream(transformer, ft, name="transformer"),
            "grid": FeatureStream(grid, gt, name="grid"),
            "subgrid": FeatureStream(subgrid, st, subgrid_mask, "subgrid"),
        }, frame_rate_hz=frame_rate_hz, duration_s=log_mel.shape[1] / frame_rate_hz,
           schema_version=f"beatllm.explore_this.{self.feature_version}.v1",
           encoder="explore_this", metadata={"native_beat_activation": intermediates["native_beat_activation"],
                                               "feature_version": self.feature_version,
                                               "context_scope": "crop_local"})
        features.validate()
        return features

