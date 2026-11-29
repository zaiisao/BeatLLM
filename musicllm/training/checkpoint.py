"""Atomic checkpoints including optimizer, scheduler, RNG, and sampler state."""
from __future__ import annotations

import hashlib
import os
from pathlib import Path
import random
import tempfile
from typing import Any

import numpy as np
import torch


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def rng_state() -> dict[str, Any]:
    return {"python": random.getstate(), "numpy": np.random.get_state(),
            "torch_cpu": torch.get_rng_state(),
            "torch_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}


def restore_rng_state(state: dict[str, Any]) -> None:
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch_cpu"])
    if state.get("torch_cuda") is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["torch_cuda"])


def checkpoint_step(payload: dict[str, Any]) -> int:
    """Read current and historical update-counter field names without guessing."""
    for key in ("cumulative_updates", "step", "updates", "presentations"):
        if payload.get(key) is not None:
            return int(payload[key])
    return 0


def save_checkpoint(path: str | Path, *, adapter: torch.nn.Module, step: int,
                    optimizer=None, scheduler=None, sampler=None,
                    config: dict | None = None, metadata: dict | None = None,
                    extra_modules: dict[str, torch.nn.Module] | None = None) -> str:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"format_version": 1, "step": int(step), "adapter": adapter.state_dict(),
               "optimizer": optimizer.state_dict() if optimizer is not None else None,
               "scheduler": scheduler.state_dict() if scheduler is not None else None,
               "sampler": sampler.state_dict() if sampler is not None else None,
               "extra_modules": {name: module.state_dict() for name, module in (extra_modules or {}).items()},
               "rng": rng_state(), "config": config or {}, "metadata": metadata or {}}
    handle, temp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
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
                    optimizer=None, scheduler=None, sampler=None,
                    restore_rng: bool = True, strict: bool = True,
                    allow_model_only: bool = True, map_location="cpu",
                    extra_modules: dict[str, torch.nn.Module] | None = None) -> dict:
    payload = torch.load(path, map_location=map_location, weights_only=False)
    state = payload.get("adapter", payload.get("state_dict", payload))
    # Historical adapter checkpoints already use unprefixed adapter parameter keys.
    adapter.load_state_dict(state, strict=strict)
    saved_modules = payload.get("extra_modules", {})
    # Historical semantic checkpoints store their probability projection
    # separately under `projection`.
    if "projection" in payload:
        saved_modules = {**saved_modules, "projection": payload["projection"]}
    for name, module in (extra_modules or {}).items():
        saved_module = saved_modules.get(name)
        if saved_module is None:
            if not allow_model_only:
                raise ValueError(f"checkpoint has no {name} state; model compatibility cannot be verified")
        else:
            module.load_state_dict(saved_module, strict=strict)
    for name, component in (("optimizer", optimizer), ("scheduler", scheduler), ("sampler", sampler)):
        saved = payload.get(name)
        if component is not None:
            if saved is None and not allow_model_only:
                raise ValueError(f"checkpoint has no {name} state; exact resume is unavailable")
            if saved is not None:
                component.load_state_dict(saved)
    if restore_rng and payload.get("rng") is not None:
        restore_rng_state(payload["rng"])
    return payload

