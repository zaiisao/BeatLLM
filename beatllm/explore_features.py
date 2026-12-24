"""The V2 Explore This representation used by O2-250.

Upstream computes all activations. These functions only collect them and
construct the three streams at their native temporal resolutions.
"""
import torch
from torch import Tensor, nn

from .encoders import FPS, Stream


def beat_meter_marginal(probabilities, subgrid_processor):
    from explore_this.model.grid_space_embedding import get_state

    if probabilities.shape[-1] != subgrid_processor.input_size:
        raise ValueError("Expected the 280-state Explore This posterior")
    index = torch.arange(probabilities.shape[-1], device=probabilities.device)
    beat_state, _ = subgrid_processor.split_combined_state(index)
    meter = get_state(beat_state)[:, 0]
    return torch.stack([probabilities[..., meter == m].sum(-1)
                        for m in range(1, 5)], -1)


def _v2_beat_features(grid_probabilities: Tensor, grid_frequencies_hz: Tensor,
                      joint_probabilities: Tensor, grid_times_s: Tensor,
                      subgrid_times_s: Tensor, subgrid_mask: Tensor,
                      subgrid_processor):
    """Corrected V2 factorized beat-Hz, derivative, and reliability features."""
    device, dtype = grid_probabilities.device, grid_probabilities.dtype
    gp = grid_probabilities / grid_probabilities.sum(-1, keepdim=True).clamp_min(1e-12)
    pj = joint_probabilities / joint_probabilities.sum(-1, keepdim=True).clamp_min(1e-12)
    pbeatmeter = beat_meter_marginal(pj, subgrid_processor)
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


def v2_features(model: nn.Module, spect: Tensor, transformer_layers):
    """Extract selected Transformer states, Grid features and valid Subgrid states."""
    captured = {}
    layers = {}
    handles = []

    def record_layer(index):
        def hook(module, inputs, output):
            layers[index] = output + inputs[0]
        return hook

    for index in transformer_layers:
        if index == "pre_grid":
            continue
        layer = model.transformer_blocks.layers[index]
        handles.append(layer[1].register_forward_hook(record_layer(index)))

    def record(name):
        def hook(module, inputs, output):
            captured[name] = output
        return hook

    for name, module in (
        ("grid_head", model.grid_block.layers[2]),
        ("subgrid_hidden", model.subgrid_block.transformer),
    ):
        handles.append(module.register_forward_hook(record(name)))

    try:
        pre_grid = model.pre_grid_forward(spect)
        grid = model.grid_forward(pre_grid)
        subgrid = model.subgrid_forward(pre_grid, grid)
    finally:
        for handle in handles:
            handle.remove()

    layer_representations = [pre_grid if index == "pre_grid" else layers[index]
                             for index in transformer_layers]
    transformer = torch.cat(layer_representations, dim=-1)
    probabilities = subgrid.features.softmax(dim=-1)
    subgrid = torch.cat((probabilities, captured["subgrid_hidden"]), dim=-1)
    frames = torch.arange(pre_grid.shape[1], device=spect.device, dtype=pre_grid.dtype) / FPS
    grid_processor = model.grid_block.grid_processor
    window = grid_processor.window_size
    grid_times = (torch.arange(grid.features.shape[1], device=spect.device,
                               dtype=pre_grid.dtype) * window + window / 2) / FPS
    gp = grid_processor.probabilities(grid.features)
    ftatum = grid_processor.bin_frequencies(grid.features) * FPS
    phase = grid_processor.phases(grid.features) * (2 * torch.pi)
    phase_sincos = torch.stack((phase.sin(), phase.cos()), dim=-1)
    fbeat, derivative, reliability = _v2_beat_features(
        gp, ftatum, probabilities, grid_times, frames, grid.mask,
        model.subgrid_block.subgrid_processor)
    beat_features = torch.stack((fbeat.clamp_min(1e-6).log(), derivative,
                                 reliability.to(gp.dtype)), dim=-1)
    grid_values = torch.cat((captured["grid_head"], gp, ftatum.clamp_min(1e-6).log(),
                             phase_sincos.flatten(-2), beat_features), dim=-1)
    mask = grid.mask[0].bool()
    return {
        "transformer": Stream(transformer[0], frames),
        "grid": Stream(grid_values[0], grid_times),
        "subgrid": Stream(subgrid[0, mask], frames[mask]),
    }
