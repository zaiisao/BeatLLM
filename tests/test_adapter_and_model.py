from __future__ import annotations

import torch

from beatllm.adapters.multistream import FullResolutionRhythmAdapter, adapter_parameter_count
from beatllm.model import BeatLLM
from beatllm.representations.temporal import AnchorConfig


def test_historical_parameter_count_and_checkpoint_shapes():
    adapter = FullResolutionRhythmAdapter(1024, 101, 536, 4096)
    assert adapter_parameter_count(adapter) == 3_139_066
    assert adapter.transformer_proj[1].weight.shape == (256, 1024)
    assert adapter.grid_proj[1].weight.shape == (256, 101)
    assert adapter.subgrid_proj[1].weight.shape == (256, 536)
    state = adapter.state_dict()
    clone = FullResolutionRhythmAdapter(1024, 101, 536, 4096)
    assert list(state) == list(clone.state_dict())
    clone.load_state_dict(state, strict=True)


def test_frozen_backbone_and_adapter_gradient(tiny_backbone, tiny_features):
    adapter = FullResolutionRhythmAdapter(1024, 101, 536, 16)
    model = BeatLLM(adapter, tiny_backbone, AnchorConfig())
    ids = torch.tensor([[15, 22, tiny_backbone.eos_token_id]])
    result = model(tiny_features, "list the beats", ids)
    assert set(result) == {"loss"}
    result["loss"].backward()
    assert result["loss"].isfinite()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in adapter.parameters())
    assert all(not p.requires_grad and p.grad is None for p in tiny_backbone.model.parameters())


def test_ground_truth_metadata_is_rejected(tiny_backbone, tiny_features):
    adapter = FullResolutionRhythmAdapter(1024, 101, 536, 16)
    model = BeatLLM(adapter, tiny_backbone)
    tiny_features.metadata["beat_times_seconds"] = [0.25]
    try:
        model.build_input(tiny_features, "question")
    except ValueError as exc:
        assert "ground-truth" in str(exc)
    else:
        raise AssertionError("ground truth must not enter student model inputs")

    tiny_features.metadata.pop("beat_times_seconds")
    tiny_features.streams["transformer"].metadata["target_downbeat_frames"] = [10]
    try:
        model.build_input(tiny_features, "question")
    except ValueError as exc:
        assert "ground-truth" in str(exc)
    else:
        raise AssertionError("ground truth in stream metadata must not enter student inputs")


def test_teacher_forced_logits_are_opt_in(tiny_backbone, tiny_features):
    adapter = FullResolutionRhythmAdapter(1024, 101, 536, 16)
    model = BeatLLM(adapter, tiny_backbone).eval()
    ids = torch.tensor([[15, 22, tiny_backbone.eos_token_id]])

    loss_only = model(tiny_features, "list the beats", ids)
    diagnostic = model(tiny_features, "list the beats", ids, return_logits=True)

    assert set(diagnostic) == {"loss", "logits"}
    assert diagnostic["logits"].shape[:2] == ids.shape
    torch.testing.assert_close(loss_only["loss"], diagnostic["loss"])
