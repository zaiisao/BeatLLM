"""Adapter optimization and explicitly defined checkpoint modes."""
from __future__ import annotations

import hashlib
import os
from pathlib import Path
import random
import tempfile
from typing import Any

import numpy as np
import torch


def build_optimizer(adapter: torch.nn.Module, *, learning_rate: float,
                    weight_decay: float = 0.01):
    return torch.optim.AdamW(
        adapter.parameters(), lr=learning_rate, weight_decay=weight_decay,
    )


def build_cosine_scheduler(optimizer, *, warmup_updates: int, total_updates: int):
    if total_updates <= 0 or warmup_updates < 0:
        raise ValueError("invalid scheduler duration")
    try:
        from transformers import get_cosine_schedule_with_warmup
    except ImportError as exc:
        raise RuntimeError("Install transformers for the historical cosine schedule") from exc
    return get_cosine_schedule_with_warmup(optimizer, warmup_updates, total_updates)


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def rng_state() -> dict[str, Any]:
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(),
        "torch_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    }


def restore_rng_state(state: dict[str, Any]) -> None:
    required = {"python", "numpy", "torch_cpu", "torch_cuda"}
    if not required.issubset(state):
        raise ValueError(f"checkpoint RNG state is incomplete: {sorted(required - state.keys())}")
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch_cpu"])
    if state["torch_cuda"] is not None:
        if not torch.cuda.is_available():
            raise RuntimeError("checkpoint contains CUDA RNG state but CUDA is unavailable")
        torch.cuda.set_rng_state_all(state["torch_cuda"])


def resolve_update_window(mode: str, *, checkpoint_update: int | None,
                         total_updates: int, schedule_updates: int) -> tuple[int, int]:
    """Resolve global update bounds for resume and fresh-schedule modes.

    Exact resume keeps the run's global endpoint. Fresh-schedule modes run a
    complete new schedule after their global checkpoint step. Historical S1
    continuation maps checkpoint 2,000 plus a 4,000-step schedule to
    [2,000, 6,000).
    """
    if total_updates <= 0 or schedule_updates <= 0:
        raise ValueError("total_updates and schedule_updates must be positive")
    if mode not in {"weights_only", "exact_resume", "phase_continuation", "s1_continuation"}:
        raise ValueError(f"unknown training mode {mode!r}")
    if mode == "exact_resume":
        if checkpoint_update is None or checkpoint_update < 0:
            raise ValueError("exact resume requires a nonnegative checkpoint update")
        start, end = checkpoint_update, total_updates
    elif mode in {"phase_continuation", "s1_continuation"}:
        if checkpoint_update is None or checkpoint_update < 0:
            raise ValueError(f"{mode} requires a nonnegative checkpoint update")
        start, end = checkpoint_update, checkpoint_update + schedule_updates
    else:
        start, end = 0, schedule_updates
    if end > total_updates or start > end:
        raise ValueError(
            f"update window [{start}, {end}) exceeds configured total_updates={total_updates}"
        )
    if mode == "s1_continuation" and end != total_updates:
        raise ValueError("historical S1 continuation schedule must end at total_updates")
    return start, end


def checkpoint_step(payload: dict[str, Any], *, allow_legacy_step: bool = False) -> int:
    """Read a saved optimizer-update counter, with explicit legacy opt-in.

    Exact resume uses only ``update_step``. The historical S1 phase format used
    ``step``; callers may allow it only for the audited S1 continuation mode.
    Presentation counts are never a fallback.
    """
    if payload.get("update_step") is not None:
        return int(payload["update_step"])
    if allow_legacy_step and payload.get("step") is not None:
        return int(payload["step"])
    raise ValueError("checkpoint has no update_step; presentation counts are not optimizer updates")


def expected_manifest_position(metadata: dict[str, Any], update_step: int) -> int:
    """Return the fixed-manifest cursor implied by the active training phase.

    Global optimizer updates and manifest position diverge for historical S1
    continuation, which restarts the manifest at row zero. New checkpoints
    record both phase origins so exact resume can validate either recipe.
    """
    update_start = int(metadata.get("phase_update_start", 0))
    manifest_start = int(metadata.get("phase_manifest_start", 0))
    if update_step < update_start or manifest_start < 0:
        raise ValueError("invalid phase origins in checkpoint metadata")
    return manifest_start + update_step - update_start


def save_checkpoint(path: str | Path, *, adapter: torch.nn.Module,
                    update_step: int,
                    optimizer=None, scheduler=None, sampler=None,
                    config: dict | None = None, metadata: dict | None = None,
                    extra_modules: dict[str, torch.nn.Module] | None = None) -> str:
    """Atomically save adapter weights and the complete resumable run state."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "format_version": 2,
        "update_step": int(update_step),
        # Keep the historical key for readers that display checkpoint progress.
        "step": int(update_step),
        "step_semantics": "optimizer_updates",
        "adapter": adapter.state_dict(),
        "optimizer": optimizer.state_dict() if optimizer is not None else None,
        "scheduler": scheduler.state_dict() if scheduler is not None else None,
        "sampler": sampler.state_dict() if sampler is not None else None,
        "extra_modules": {
            name: module.state_dict() for name, module in (extra_modules or {}).items()
        },
        "rng": rng_state(),
        "config": config or {},
        "metadata": metadata or {},
    }
    handle, temp_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent,
    )
    os.close(handle)
    try:
        torch.save(payload, temp_name)
        with open(temp_name, "rb") as stream:
            os.fsync(stream.fileno())
        os.replace(temp_name, path)
    finally:
        if os.path.exists(temp_name):
            os.unlink(temp_name)
    return sha256_file(path)


def load_checkpoint(path: str | Path, *, adapter: torch.nn.Module,
                    mode: str = "weights_only", optimizer=None, scheduler=None,
                    sampler=None, expected_signature: dict[str, Any] | None = None,
                    manifest_sha256: str | None = None,
                    strict: bool = True, map_location="cpu",
                    extra_modules: dict[str, torch.nn.Module] | None = None) -> dict:
    """Load weights, or restore every component required for an exact resume.

    ``weights_only`` loads only model weights. ``exact_resume`` restores every
    run component, including the scheduler and data position. ``phase_continuation``
    restores optimizer, sampler, and RNG state but leaves the fresh scheduler
    supplied by the caller untouched. ``s1_continuation`` reproduces the
    historical S1 phase recipe: optimizer state is restored, while scheduler,
    sampler, and RNG are fresh and a fixed manifest starts at row zero.
    """
    modes = {"weights_only", "exact_resume", "phase_continuation", "s1_continuation"}
    if mode not in modes:
        raise ValueError(f"unknown checkpoint mode {mode!r}")
    payload = torch.load(path, map_location=map_location, weights_only=False)
    if not isinstance(payload, dict):
        raise ValueError("checkpoint must contain a mapping")
    state = payload.get("adapter", payload.get("state_dict", payload))
    adapter.load_state_dict(state, strict=strict)

    if mode == "exact_resume":
        required = {"update_step", "optimizer", "scheduler", "sampler", "rng", "metadata"}
        missing = {key for key in required if payload.get(key) is None}
        if missing:
            raise ValueError(f"exact resume requires checkpoint state: {sorted(missing)}")
        if optimizer is None or scheduler is None or sampler is None:
            raise ValueError("exact resume requires optimizer, scheduler, and sampler objects")
        if not isinstance(payload["sampler"], dict) or "manifest_position" not in payload["sampler"]:
            raise ValueError("exact resume requires a saved fixed-manifest position")
        if not isinstance(payload["rng"], dict):
            raise ValueError("exact resume requires complete RNG state")
        if not isinstance(payload["metadata"], dict):
            raise ValueError("exact resume requires checkpoint metadata")
        if int(payload["update_step"]) < 0:
            raise ValueError("checkpoint update_step must be nonnegative")
        if manifest_sha256 is None:
            raise ValueError("exact resume requires the current training manifest hash")
        saved_manifest = payload["metadata"].get("train_manifest_sha256")
        if saved_manifest != manifest_sha256:
            raise ValueError("training manifest hash differs from the exact-resume checkpoint")
        if expected_signature is None:
            raise ValueError("exact resume requires the current schedule signature")
        saved_signature = payload["metadata"].get("resume_signature")
        if saved_signature != expected_signature:
            raise ValueError("schedule or model configuration differs from the exact-resume checkpoint")

    if mode in {"phase_continuation", "s1_continuation"}:
        required = {"optimizer", "sampler", "rng"}
        missing = {key for key in required if payload.get(key) is None}
        if missing:
            raise ValueError(f"phase continuation requires checkpoint state: {sorted(missing)}")
        if optimizer is None:
            raise ValueError("phase continuation requires an optimizer object")
        if mode == "phase_continuation" and sampler is None:
            raise ValueError("phase continuation requires a sampler object")
        if not isinstance(payload["sampler"], dict) or not isinstance(payload["rng"], dict):
            raise ValueError("phase continuation requires valid sampler and RNG state")

    saved_modules = payload.get("extra_modules", {})
    if "projection" in payload:
        saved_modules = {**saved_modules, "projection": payload["projection"]}
    for name, module in (extra_modules or {}).items():
        saved_module = saved_modules.get(name)
        if saved_module is None:
            if mode in {"exact_resume", "phase_continuation", "s1_continuation"}:
                raise ValueError(f"exact resume checkpoint lacks {name} state")
            continue
        module.load_state_dict(saved_module, strict=strict)

    if mode == "exact_resume":
        optimizer.load_state_dict(payload["optimizer"])
        scheduler.load_state_dict(payload["scheduler"])
        sampler.load_state_dict(payload["sampler"])
        restore_rng_state(payload["rng"])
    elif mode == "phase_continuation":
        optimizer.load_state_dict(payload["optimizer"])
        sampler.load_state_dict(payload["sampler"])
        restore_rng_state(payload["rng"])
    elif mode == "s1_continuation":
        optimizer.load_state_dict(payload["optimizer"])
    return payload
