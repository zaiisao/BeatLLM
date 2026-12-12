import random

import numpy as np
import pytest
import torch
from torch import nn

from beatllm.data.sampling import ManifestExampleSampler
from beatllm.training import (checkpoint_step, load_checkpoint, save_checkpoint,
                              expected_manifest_position, resolve_update_window)


_ROWS = [
    {"recording_id": "a", "start_frame": 0, "corpus": "asap"},
    {"recording_id": "b", "start_frame": 5, "corpus": "asap"},
]
_SIGNATURE = {"schedule_updates": 4, "learning_rate": 0.001}


def _components(seed=3):
    torch.manual_seed(seed)
    model = nn.Linear(2, 2)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: 1.0)
    sampler = ManifestExampleSampler(_ROWS, seed=seed)
    return model, optimizer, scheduler, sampler


def test_weights_only_load_starts_fresh_optimizer_and_sampler(tmp_path):
    source, optimizer, scheduler, sampler = _components()
    sampler.sample_index(0)
    path = tmp_path / "weights.pt"
    save_checkpoint(path, adapter=source, update_step=1, optimizer=optimizer,
                    scheduler=scheduler, sampler=sampler)

    target, fresh_optimizer, fresh_scheduler, fresh_sampler = _components(seed=8)
    fresh_rng = torch.get_rng_state().clone()
    load_checkpoint(path, adapter=target, mode="weights_only")

    assert all(torch.equal(a, b) for a, b in zip(source.parameters(), target.parameters()))
    assert not fresh_optimizer.state
    assert fresh_scheduler.last_epoch == 0
    assert fresh_sampler.manifest_position == 0
    assert torch.equal(torch.get_rng_state(), fresh_rng)


def test_exact_resume_restores_all_run_state(tmp_path):
    source, optimizer, scheduler, sampler = _components()
    sampler.sample_index(0)
    loss = source(torch.ones(1, 2)).sum()
    loss.backward()
    optimizer.step()
    scheduler.step()
    random.seed(71)
    np.random.seed(71)
    torch.manual_seed(71)
    path = tmp_path / "resume.pt"
    save_checkpoint(
        path, adapter=source, update_step=1, optimizer=optimizer,
        scheduler=scheduler, sampler=sampler,
        metadata={"train_manifest_sha256": "manifest", "resume_signature": _SIGNATURE},
    )

    target, target_optimizer, target_scheduler, target_sampler = _components(seed=9)
    payload = load_checkpoint(
        path, adapter=target, mode="exact_resume", optimizer=target_optimizer,
        scheduler=target_scheduler, sampler=target_sampler,
        expected_signature=_SIGNATURE, manifest_sha256="manifest",
    )

    assert checkpoint_step(payload) == 1
    assert target_sampler.manifest_position == 1
    assert target_sampler.presentations == 1
    assert target_scheduler.state_dict() == scheduler.state_dict()
    assert target_optimizer.state_dict()["state"].keys() == optimizer.state_dict()["state"].keys()
    assert all(torch.equal(a, b) for a, b in zip(source.parameters(), target.parameters()))


def test_exact_resume_fails_on_missing_state_or_changed_manifest(tmp_path):
    model, _, _, _ = _components()
    path = tmp_path / "incomplete.pt"
    torch.save({"adapter": model.state_dict(), "presentations": 400}, path)
    target, optimizer, scheduler, sampler = _components(seed=9)
    with pytest.raises(ValueError, match="requires checkpoint state"):
        load_checkpoint(path, adapter=target, mode="exact_resume", optimizer=optimizer,
                        scheduler=scheduler, sampler=sampler,
                        expected_signature=_SIGNATURE, manifest_sha256="manifest")

    path = tmp_path / "complete.pt"
    save_checkpoint(
        path, adapter=model, update_step=0, optimizer=optimizer,
        scheduler=scheduler, sampler=sampler,
        metadata={"train_manifest_sha256": "old", "resume_signature": _SIGNATURE},
    )
    with pytest.raises(ValueError, match="manifest hash differs"):
        load_checkpoint(path, adapter=target, mode="exact_resume", optimizer=optimizer,
                        scheduler=scheduler, sampler=sampler,
                        expected_signature=_SIGNATURE, manifest_sha256="new")


def test_presentations_are_never_used_as_update_counter():
    with pytest.raises(ValueError, match="presentation counts"):
        checkpoint_step({"presentations": 6000})


def test_fixed_manifest_sampler_advances_and_restores_position():
    sampler = ManifestExampleSampler(_ROWS, seed=1)
    sampler.sample_index(0)
    state = sampler.state_dict()
    restored = ManifestExampleSampler(_ROWS, seed=5)
    restored.load_state_dict(state)
    assert restored.manifest_position == 1
    assert restored.sample_index(1) == _ROWS[1]
    with pytest.raises(ValueError, match="advance sequentially"):
        restored.sample_index(1)


def _resume_components(seed=3):
    torch.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed)
    model = nn.Linear(2, 1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda step: max(0.0, 1.0 - step / 6),
    )
    sampler = ManifestExampleSampler(_ROWS * 3, seed=seed)
    return model, optimizer, scheduler, sampler


def _toy_update(model, optimizer, scheduler, sampler, *, fixed, update):
    row = sampler.sample_index(update) if fixed else sampler.sample()
    index = _ROWS.index(row)
    x = torch.tensor([[float(index + 1), float(update + 1)]])
    # Include global RNG in the training path so resume tests exercise it.
    x = x + torch.rand_like(x) * 0.01
    loss = model(x).square().mean()
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()
    scheduler.step()


def _assert_nested_equal(left, right):
    if isinstance(left, torch.Tensor):
        assert torch.equal(left, right)
    elif isinstance(left, dict):
        assert left.keys() == right.keys()
        for key in left:
            _assert_nested_equal(left[key], right[key])
    elif isinstance(left, (tuple, list)):
        assert len(left) == len(right)
        for a, b in zip(left, right):
            _assert_nested_equal(a, b)
    else:
        assert left == right


@pytest.mark.parametrize("fixed", [False, True], ids=["randomized", "fixed-manifest"])
def test_exact_resume_matches_uninterrupted_training(tmp_path, fixed):
    uninterrupted = _resume_components()
    model, optimizer, scheduler, sampler = uninterrupted
    for update in range(2):
        _toy_update(model, optimizer, scheduler, sampler, fixed=fixed, update=update)
    path = tmp_path / f"exact-{fixed}.pt"
    save_checkpoint(
        path, adapter=model, update_step=2, optimizer=optimizer,
        scheduler=scheduler, sampler=sampler,
        metadata={"train_manifest_sha256": "manifest", "resume_signature": _SIGNATURE},
    )
    for update in range(2, 5):
        _toy_update(model, optimizer, scheduler, sampler, fixed=fixed, update=update)

    resumed = _resume_components(seed=19)
    resumed_model, resumed_optimizer, resumed_scheduler, resumed_sampler = resumed
    payload = load_checkpoint(
        path, adapter=resumed_model, mode="exact_resume",
        optimizer=resumed_optimizer, scheduler=resumed_scheduler,
        sampler=resumed_sampler, expected_signature=_SIGNATURE,
        manifest_sha256="manifest",
    )
    for update in range(checkpoint_step(payload), 5):
        _toy_update(resumed_model, resumed_optimizer, resumed_scheduler,
                    resumed_sampler, fixed=fixed, update=update)

    assert all(torch.equal(a, b) for a, b in zip(model.parameters(), resumed_model.parameters()))
    _assert_nested_equal(optimizer.state_dict(), resumed_optimizer.state_dict())
    _assert_nested_equal(scheduler.state_dict(), resumed_scheduler.state_dict())
    _assert_nested_equal(sampler.state_dict(), resumed_sampler.state_dict())


def test_phase_continuation_restores_training_state_but_starts_fresh_schedule(tmp_path):
    model, optimizer, scheduler, sampler = _resume_components()
    for update in range(2):
        _toy_update(model, optimizer, scheduler, sampler, fixed=False, update=update)
    path = tmp_path / "phase.pt"
    save_checkpoint(path, adapter=model, update_step=2, optimizer=optimizer,
                    scheduler=scheduler, sampler=sampler)
    saved_rng = torch.get_rng_state().clone()

    target, target_optimizer, fresh_scheduler, target_sampler = _resume_components(seed=23)
    payload = load_checkpoint(
        path, adapter=target, mode="phase_continuation",
        optimizer=target_optimizer, scheduler=fresh_scheduler, sampler=target_sampler,
    )
    assert payload["update_step"] == 2  # Historical presentation key is informational here.
    assert scheduler.last_epoch != fresh_scheduler.last_epoch
    _assert_nested_equal(optimizer.state_dict(), target_optimizer.state_dict())
    _assert_nested_equal(sampler.state_dict(), target_sampler.state_dict())
    assert torch.equal(torch.get_rng_state(), saved_rng)


def test_historical_s1_mode_restores_optimizer_only_and_fresh_schedule(tmp_path):
    model, optimizer, scheduler, sampler = _resume_components()
    _toy_update(model, optimizer, scheduler, sampler, fixed=False, update=0)
    path = tmp_path / "s1.pt"
    save_checkpoint(path, adapter=model, update_step=1, optimizer=optimizer,
                    scheduler=scheduler, sampler=sampler)

    target, target_optimizer, fresh_scheduler, target_sampler = _resume_components(seed=29)
    before_rng = torch.get_rng_state().clone()
    before_sampler = target_sampler.state_dict()
    load_checkpoint(path, adapter=target, mode="s1_continuation",
                    optimizer=target_optimizer, scheduler=fresh_scheduler,
                    sampler=None)
    _assert_nested_equal(target_optimizer.state_dict(), optimizer.state_dict())
    assert fresh_scheduler.last_epoch == 0
    assert target_sampler.state_dict() == before_sampler
    assert torch.equal(torch.get_rng_state(), before_rng)


@pytest.mark.parametrize(("mode", "checkpoint", "expected"), [
    ("weights_only", None, (0, 6000)),
    ("exact_resume", 2000, (2000, 6000)),
    ("phase_continuation", 2000, (2000, 6000)),
    ("s1_continuation", 2000, (2000, 6000)),
])
def test_training_modes_resolve_global_s1_window(mode, checkpoint, expected):
    assert resolve_update_window(
        mode, checkpoint_update=checkpoint, total_updates=6000,
        schedule_updates=4000 if checkpoint else 6000,
    ) == expected


def test_phase_continuation_uses_fresh_schedule_duration_from_checkpoint():
    assert resolve_update_window(
        "phase_continuation", checkpoint_update=1000, total_updates=1500,
        schedule_updates=500,
    ) == (1000, 1500)


def test_update_window_rejects_schedule_past_global_endpoint():
    with pytest.raises(ValueError, match="exceeds configured total_updates"):
        resolve_update_window(
            "s1_continuation", checkpoint_update=2000, total_updates=5500,
            schedule_updates=4000,
        )


def test_historical_step_field_is_only_accepted_for_explicit_s1_continuation():
    with pytest.raises(ValueError, match="presentation counts"):
        checkpoint_step({"step": 2000})
    assert checkpoint_step({"step": 2000}, allow_legacy_step=True) == 2000
    with pytest.raises(ValueError, match="presentation counts"):
        checkpoint_step({"presentations": 2000}, allow_legacy_step=True)


def test_s1_continuation_schedule_must_reach_configured_cumulative_endpoint():
    with pytest.raises(ValueError, match="must end at total_updates"):
        resolve_update_window(
            "s1_continuation", checkpoint_update=2000, total_updates=6000,
            schedule_updates=3000,
        )


def test_exact_resume_manifest_cursor_is_phase_relative_for_s1_continuation():
    metadata = {"phase_update_start": 2000, "phase_manifest_start": 0}
    assert expected_manifest_position(metadata, 2250) == 250
    assert expected_manifest_position(metadata, 6000) == 4000


def test_exact_resume_manifest_cursor_tracks_restored_phase_position():
    metadata = {"phase_update_start": 1500, "phase_manifest_start": 37}
    assert expected_manifest_position(metadata, 1600) == 137
