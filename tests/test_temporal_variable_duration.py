import torch
from torch import nn

from beatllm.encoders.base import FeatureStream, MusicalFeatures
from beatllm.model import BeatLLM

from beatllm.representations.temporal import (
    AnchorConfig,
    chronological_latents_only,
    interleave_explicit_anchors,
)


class TimestampTokenizer:
    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": [round(float(text[:-1]) * 100)]}


def embed(ids):
    values = ids.float().unsqueeze(-1)
    return values.expand(*values.shape[:-1], 2)


def test_five_second_anchor_sequence_still_uses_250_frame_grid():
    rate = 50.0
    frame_times = torch.arange(250) / rate
    frame_latents = torch.zeros(250, 2)
    auxiliary_times = torch.tensor([1.5, 4.9])
    auxiliary_latents = torch.ones(2, 2)

    sequence = interleave_explicit_anchors(
        frame_latents, frame_times, auxiliary_latents, auxiliary_times,
        TimestampTokenizer(), embed, AnchorConfig(frame_rate_hz=rate),
    )

    # Each of the 250 frames keeps its timestamp token and latent; both
    # auxiliary tokens remain in the five-second crop.
    assert sequence.shape == (1, 502, 2)
    assert torch.equal(sequence[0, 0], torch.zeros(2))
    assert torch.equal(sequence[0, 1], torch.zeros(2))
    assert (sequence[0] == torch.ones(2)).all(dim=-1).sum().item() == 2


def test_explicit_anchors_include_auxiliary_features_after_five_seconds():
    rate = 50.0
    frame_times = torch.arange(500) / rate
    frame_latents = torch.zeros(500, 2)
    auxiliary_times = torch.tensor([5.5, 9.9, 10.0])
    auxiliary_latents = torch.tensor([[1.0, 1.0], [2.0, 2.0], [3.0, 3.0]])

    sequence = interleave_explicit_anchors(
        frame_latents, frame_times, auxiliary_latents, auxiliary_times,
        TimestampTokenizer(), embed, AnchorConfig(frame_rate_hz=rate),
    )

    # The two in-crop tokens are retained; the token at the exclusive crop
    # boundary is dropped.
    assert sequence.shape == (1, 1002, 2)
    assert torch.any(torch.all(sequence[0] == torch.tensor([1.0, 1.0]), dim=-1))
    assert torch.any(torch.all(sequence[0] == torch.tensor([2.0, 2.0]), dim=-1))
    assert not torch.any(torch.all(sequence[0] == torch.tensor([3.0, 3.0]), dim=-1))


def test_chronological_ablation_accepts_variable_duration():
    rate = 50.0
    frame_times = torch.arange(500) / rate
    frame_latents = torch.zeros(500, 2)
    auxiliary_times = torch.tensor([5.5, 10.0])
    auxiliary_latents = torch.ones(2, 2)

    sequence = chronological_latents_only(
        frame_latents, frame_times, auxiliary_latents, auxiliary_times,
        AnchorConfig(frame_rate_hz=rate),
    )

    assert sequence.shape == (1, 501, 2)


def test_nonstandard_duration_and_exclusive_boundary():
    rate = 50.0
    frame_count = 367
    duration = frame_count / rate
    frames = torch.zeros(frame_count, 2)
    frame_times = torch.arange(frame_count) / rate
    aux_times = torch.tensor([duration - 0.02, duration, duration + 0.02])
    aux = torch.tensor([[1001., 1001.], [1002., 1002.], [1003., 1003.]])

    sequence = interleave_explicit_anchors(
        frames, frame_times, aux, aux_times, TimestampTokenizer(), embed,
        AnchorConfig(frame_rate_hz=rate),
    )

    assert sequence.shape == (1, frame_count * 2 + 1, 2)
    assert torch.any(torch.all(sequence[0] == aux[0], dim=-1))
    assert not torch.any(torch.all(sequence[0] == aux[1], dim=-1))
    assert not torch.any(torch.all(sequence[0] == aux[2], dim=-1))


class _CapturingAdapter(nn.Module):
    def __init__(self):
        super().__init__()
        self.lengths = None

    def forward(self, transformer, grid, subgrid, transformer_times,
                grid_times, subgrid_times, *, subgrid_mask):
        self.lengths = (transformer.shape[1], grid.shape[1], subgrid.shape[1])
        values = torch.cat((transformer, grid, subgrid[:, :, :2]), dim=1)
        times = torch.cat((transformer_times, grid_times, subgrid_times), dim=1)
        return values, times, torch.ones_like(times, dtype=torch.bool)


class _FrozenBackbone:
    def freeze(self):
        pass


def test_adapter_drops_padded_features_and_checks_crop_extent():
    frame_count = 367
    duration = frame_count / 50
    frame_valid = torch.arange(400)[None] < frame_count
    grid_valid = torch.arange(20)[None] < 12
    subgrid_valid = torch.arange(160)[None] < 120
    frames_t = (torch.arange(400).float() / 50)[None]
    grid_t = (torch.arange(20).float() * .5)[None]
    subgrid_t = (torch.arange(160).float() * .05)[None]
    features = MusicalFeatures({
        "transformer": FeatureStream(torch.zeros(1, 400, 2), frames_t,
                                     frame_valid, "transformer"),
        "grid": FeatureStream(torch.zeros(1, 20, 2), grid_t,
                              grid_valid, "grid"),
        "subgrid": FeatureStream(torch.zeros(1, 160, 280), subgrid_t,
                                 subgrid_valid, "subgrid"),
    }, 50, duration)
    adapter = _CapturingAdapter()
    model = BeatLLM(adapter, _FrozenBackbone())
    frame, frame_times, auxiliary, auxiliary_times = model.adapter_inputs(features)

    assert adapter.lengths == (367, 12, 120)
    assert frame.shape == (367, 2)
    assert frame_times[0].item() == 0
    assert torch.isclose(frame_times[-1], torch.tensor((frame_count - 1) / 50))
    assert auxiliary.shape[0] == 132

    features.duration_s += .01
    try:
        model.adapter_inputs(features)
    except ValueError as exc:
        assert "crop duration" in str(exc)
    else:
        raise AssertionError("inconsistent frame extent was accepted")


def test_tied_coordinates_keep_anchor_frame_grid_subgrid_order_and_gradients():
    rate = 50.0
    frames = torch.tensor([[10., 0.], [11., 0.]], requires_grad=True)
    frame_times = torch.arange(2) / rate
    auxiliary = torch.tensor([[100., 0.], [200., 0.]], requires_grad=True)
    auxiliary_times = torch.tensor([0.0, 0.02], dtype=torch.float32)

    sequence = interleave_explicit_anchors(
        frames, frame_times, auxiliary, auxiliary_times,
        TimestampTokenizer(), lambda ids: torch.stack((ids.float() + 1000, ids.float() * 0), -1),
        AnchorConfig(frame_rate_hz=rate),
    )

    assert sequence[0, :, 0].tolist() == [1000, 10, 100, 200, 1002, 11]
    sequence.sum().backward()
    assert torch.equal(frames.grad, torch.ones_like(frames))
    assert torch.equal(auxiliary.grad, torch.ones_like(auxiliary))


def test_timestamp_ids_are_cached_and_embedding_lookup_is_batched():
    class CountingTokenizer(TimestampTokenizer):
        def __init__(self):
            self.calls = 0

        def __call__(self, text, add_special_tokens=False):
            self.calls += 1
            return super().__call__(text, add_special_tokens)

    tokenizer = CountingTokenizer()
    embed_calls = []
    def counting_embed(ids):
        embed_calls.append(ids.numel())
        return embed(ids)

    frames = torch.zeros(4, 2)
    frame_times = torch.arange(4) / 50
    aux = torch.zeros(0, 2)
    aux_times = torch.zeros(0)
    config = AnchorConfig()
    interleave_explicit_anchors(frames, frame_times, aux, aux_times,
                                tokenizer, counting_embed, config)
    interleave_explicit_anchors(frames, frame_times, aux, aux_times,
                                tokenizer, counting_embed, config)

    assert tokenizer.calls == 4
    assert embed_calls == [4, 4]


def test_nonstandard_frame_rate_must_match_coordinates():
    frames = torch.zeros(6, 2)
    frame_times = torch.arange(6, dtype=torch.float32) / 50
    auxiliary = torch.zeros(0, 2)
    try:
        chronological_latents_only(
            frames, frame_times, auxiliary, torch.zeros(0),
            AnchorConfig(frame_rate_hz=37.5),
        )
    except ValueError as exc:
        assert "configured crop frame rate" in str(exc)
    else:
        raise AssertionError("frame-rate-inconsistent coordinates were accepted")


def test_float32_exclusive_boundary_matches_python_float_semantics():
    rate = 50.0
    frame_count = 367
    duration = frame_count / rate
    frames = torch.zeros(frame_count, 2)
    frame_times = torch.arange(frame_count, dtype=torch.float32) / rate
    auxiliary_times = torch.tensor([duration - 0.02, duration, duration + 0.02],
                                   dtype=torch.float32)
    auxiliary = torch.tensor([[101., 0.], [102., 0.], [103., 0.]])
    result = chronological_latents_only(
        frames, frame_times, auxiliary, auxiliary_times,
        AnchorConfig(frame_rate_hz=rate),
    )
    assert torch.any(torch.all(result[0] == auxiliary[0], dim=-1))
    assert not torch.any(torch.all(result[0] == auxiliary[1], dim=-1))
    assert not torch.any(torch.all(result[0] == auxiliary[2], dim=-1))


def test_tied_grid_and_subgrid_latents_keep_input_order():
    frames = torch.tensor([[10., 10.]])
    frame_times = torch.tensor([0.0])
    auxiliary = torch.tensor([[100., 100.], [200., 200.]])
    auxiliary_times = torch.tensor([0.0, 0.0])
    sequence = interleave_explicit_anchors(
        frames, frame_times, auxiliary, auxiliary_times,
        TimestampTokenizer(), lambda ids: ids.float().unsqueeze(-1).expand(-1, 2),
        AnchorConfig(),
    )
    assert sequence[0, :, 0].tolist() == [0.0, 10.0, 100.0, 200.0]


def test_neutral_and_no_anchor_controls_keep_their_distinct_layouts():
    frames = torch.tensor([[10.0, 10.0]])
    frame_times = torch.tensor([0.0])
    auxiliary = torch.zeros(0, 2)
    auxiliary_times = torch.zeros(0)
    tokenizer = TimestampTokenizer()

    native = interleave_explicit_anchors(
        frames, frame_times, auxiliary, auxiliary_times, tokenizer, embed,
    )
    neutral = interleave_explicit_anchors(
        frames, frame_times, auxiliary, auxiliary_times, tokenizer, embed,
        neutral_anchor_token_id=7,
    )
    without_anchors = chronological_latents_only(
        frames, frame_times, auxiliary, auxiliary_times,
    )

    assert native[0, :, 0].tolist() == [0.0, 10.0]
    assert neutral[0, :, 0].tolist() == [7.0, 10.0]
    assert without_anchors[0, :, 0].tolist() == [10.0]
