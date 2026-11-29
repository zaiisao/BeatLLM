"""Shared command helpers for config and prepared-example workflows."""
from __future__ import annotations

import json
import os
from pathlib import Path
import re
from typing import Any

import torch
import yaml

from musicllm.data.annotations import RhythmAnnotations
from musicllm.data.datasets import read_jsonl
from musicllm.data.features import load_feature_cache, load_legacy_explicit_anchor_cache
from musicllm.tasks.beat import BeatEvent, excerpt_events
from musicllm.tasks.rhythm_qa import question_for, response_for


def load_yaml(path: str | Path) -> dict[str, Any]:
    config = yaml.safe_load(Path(path).read_text()) or {}
    def expand(value):
        if isinstance(value, str):
            return os.path.expandvars(value)
        if isinstance(value, list):
            return [expand(x) for x in value]
        if isinstance(value, dict):
            return {k: expand(v) for k, v in value.items()}
        return value
    return expand(config)


def resolve(path: str | Path, config_path: str | Path) -> Path:
    p = Path(path).expanduser()
    return p if p.is_absolute() else Path(config_path).resolve().parent / p


def load_features_for_row(row: dict, cache_root: str | Path | None = None,
                          device: torch.device | str = "cpu"):
    path = Path(row["feature_cache"])
    if not path.is_absolute() and cache_root is not None:
        path = Path(cache_root) / path
    if row.get("feature_cache_format") == "legacy_explicit_anchor_npz":
        required = ("feature_version", "feature_context_scope", "crop_duration_s")
        missing = [key for key in required if row.get(key) is None]
        if missing:
            raise ValueError(f"legacy cache manifest row must declare {missing}")
        return load_legacy_explicit_anchor_cache(
            path, duration_s=float(row["crop_duration_s"]),
            feature_version=str(row["feature_version"]),
            context_scope=str(row["feature_context_scope"]),
            recording_id=str(row.get("recording_id", "unknown")), device=device)
    return load_feature_cache(path, device=device)


def row_events(row: dict, frame_rate_hz: float = 50.0) -> tuple[list[BeatEvent], bool]:
    if "target_frames" in row:
        frames = row["target_frames"]
        downbeats = row.get("target_downbeat_frames")
        if downbeats is None:
            if "beat_values" not in row and "beat_positions" not in row:
                available = False
                downbeats = set()
            else:
                available = True
                positions = row.get("beat_values", row.get("beat_positions"))
                downbeats = {f for f, pos in zip(frames, positions) if int(pos) == 1}
        else:
            available = True
            downbeats = set(downbeats)
        return [BeatEvent(int(f), int(f) in downbeats) for f in frames], available
    times = row.get("beat_times_seconds", row.get("beat_times_s"))
    if times is None:
        raise ValueError(f"row {row.get('recording_id')} lacks beat annotations")
    start = float(row.get("start_s", 0.0))
    duration = float(row.get("duration_s", 5.0))
    positions = row.get("beat_values", row.get("beat_positions"))
    available = positions is not None
    return excerpt_events(times, start, duration, frame_rate_hz, positions), available


def row_task(row: dict) -> str:
    return str(row.get("task", "beat_list"))


def row_question(row: dict) -> str:
    return str(row.get("question") or row.get("instruction") or question_for(row_task(row)))


def row_target(row: dict, frame_rate_hz: float = 50.0, decimals: int = 2) -> str:
    family = row_task(row)
    if family not in {"beat_list", "downbeat_list", "joint_list"}:
        target = row.get("target_response", row.get("target_text", row.get("target")))
        if target is None:
            raise ValueError(f"row {row.get('recording_id')} lacks a recorded task target")
        return str(target)
    events, available = row_events(row, frame_rate_hz)
    return response_for(family, events, frame_rate_hz=frame_rate_hz,
                        decimals=decimals, downbeats_available=available)


def target_token_ids(tokenizer, text: str, device: torch.device) -> torch.Tensor:
    ids = tokenizer(text, add_special_tokens=False)["input_ids"]
    ids.append(int(tokenizer.eos_token_id))
    return torch.tensor(ids, dtype=torch.long, device=device).unsqueeze(0)


def write_jsonl(path: str | Path, rows: list[dict]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")

