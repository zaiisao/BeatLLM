"""Beat event serialization used by explicit-anchor experiments."""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Sequence


@dataclass(frozen=True, order=True)
class BeatEvent:
    frame: int
    downbeat: bool = False


def quantize_time(time_s: float, frame_rate_hz: float = 50.0) -> int:
    """Historical nearest-frame rule: floor(t * rate + 0.5)."""
    if not math.isfinite(time_s) or frame_rate_hz <= 0:
        raise ValueError("time must be finite and frame rate positive")
    return math.floor(time_s * frame_rate_hz + 0.5)


def excerpt_events(times_s: Sequence[float], start_s: float, duration_s: float,
                   frame_rate_hz: float = 50.0,
                   downbeat_positions: Sequence[int] | None = None) -> list[BeatEvent]:
    """Create crop-relative events; annotations are never used as model inputs."""
    if start_s < 0 or duration_s <= 0:
        raise ValueError("invalid excerpt interval")
    positions = list(downbeat_positions) if downbeat_positions is not None else None
    if positions is not None and len(positions) != len(times_s):
        raise ValueError("downbeat annotations must align one-to-one with beat times")
    events = []
    for i, time_s in enumerate(times_s):
        time_s = float(time_s)
        if start_s <= time_s < start_s + duration_s:
            frame = quantize_time(time_s - start_s, frame_rate_hz)
            if frame < round(duration_s * frame_rate_hz):
                events.append(BeatEvent(frame, positions is not None and int(positions[i]) == 1))
    # Stable sorting intentionally retains duplicate annotation rows.
    return sorted(events)


def format_beat_times(events: Sequence[BeatEvent], frame_rate_hz: float = 50.0,
                      decimals: int = 2, empty: str = "") -> str:
    return ", ".join(f"{event.frame / frame_rate_hz:.{decimals}f}" for event in events) or empty

