"""Downbeat-only response formatting."""
from __future__ import annotations
from typing import Sequence
from .beat import BeatEvent, format_beat_times


def format_downbeats(events: Sequence[BeatEvent], frame_rate_hz: float = 50.0,
                     decimals: int = 2, empty: str = "NONE") -> str:
    return format_beat_times([event for event in events if event.downbeat],
                             frame_rate_hz, decimals, empty)

