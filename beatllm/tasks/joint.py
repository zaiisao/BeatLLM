"""Typed chronological beat/downbeat response formatting."""
from __future__ import annotations
from typing import Sequence
from .beat import BeatEvent


def format_joint(events: Sequence[BeatEvent], frame_rate_hz: float = 50.0,
                 decimals: int = 2, empty: str = "NONE") -> str:
    if not events:
        return empty
    ordered = sorted(events, key=lambda event: event.frame)
    return "\n".join(f"{event.frame / frame_rate_hz:.{decimals}f}: {'DB' if event.downbeat else 'B'}"
                     for event in ordered)

