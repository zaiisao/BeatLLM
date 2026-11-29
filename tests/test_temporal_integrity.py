from __future__ import annotations

import torch
from dataclasses import replace

from musicllm.data.features import crop_features
from musicllm.representations.temporal import AnchorConfig, interleave_explicit_anchors, timestamp_text


class OneTokenTokenizer:
    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": [int(round(float(text[:-1]) * 50)) + 2]}


def test_frame_timestamp_construction_and_anchor_order():
    cfg = AnchorConfig()
    assert timestamp_text(0, cfg) == "0.00:"
    assert timestamp_text(249, cfg) == "4.98:"
    frame = torch.ones(250, 4)
    times = torch.arange(250, dtype=torch.float32) / 50
    auxiliary = torch.full((2, 4), 2.0)
    auxiliary_times = torch.tensor([0.0, 0.02])
    def embed(ids):
        return ids.float().unsqueeze(-1).expand(-1, 4)
    seq = interleave_explicit_anchors(frame, times, auxiliary, auxiliary_times,
                                      OneTokenTokenizer(), embed, cfg)[0]
    assert seq.shape[0] == 250 * 2 + 2
    assert torch.equal(seq[:3, 0], torch.tensor([2.0, 1.0, 2.0]))
    # Equal-time order at 20 ms is timestamp, frame, auxiliary.
    assert torch.equal(seq[3:6, 0], torch.tensor([3.0, 1.0, 2.0]))


def test_quantization_boundaries_and_crop_relative_features(tiny_features):
    from musicllm.tasks.beat import quantize_time
    assert quantize_time(0.009, 50) == 0
    assert quantize_time(0.010, 50) == 1
    leaky = replace(tiny_features, metadata={"context_scope": "full_recording"})
    with pytest.raises(ValueError, match="full-context"):
        crop_features(leaky, 0, 1)
    crop = crop_features(tiny_features, 0, 5)
    assert crop.duration_s == 5
    assert torch.equal(crop.streams["transformer"].times_s[0], tiny_features.streams["transformer"].times_s)


import pytest

