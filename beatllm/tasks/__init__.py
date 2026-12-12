"""Beat event targets, task wording, and response formatting."""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Mapping, Sequence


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
    """Create crop-relative events; annotations are never model inputs."""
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


def format_downbeats(events: Sequence[BeatEvent], frame_rate_hz: float = 50.0,
                     decimals: int = 2, empty: str = "NONE") -> str:
    downbeats = [event for event in events if event.downbeat]
    return format_beat_times(downbeats, frame_rate_hz, decimals, empty)


def format_joint(events: Sequence[BeatEvent], frame_rate_hz: float = 50.0,
                 decimals: int = 2, empty: str = "NONE") -> str:
    if not events:
        return empty
    ordered = sorted(events, key=lambda event: event.frame)
    return "\n".join(
        f"{event.frame / frame_rate_hz:.{decimals}f}: {'DB' if event.downbeat else 'B'}"
        for event in ordered
    )


QUESTIONS = {
    "beat_list": "Return every beat time in this five-second excerpt as an ascending comma-separated list of seconds with two decimal places. Return only the list.",
    "downbeat_list": "Return every downbeat time in this five-second excerpt as an ascending comma-separated list of seconds with two decimal places. If there are no downbeats, return NONE. Return only the list.",
    "joint_list": "List every beat in chronological order as timestamp: DB for a downbeat or timestamp: B for an ordinary beat, one event per line, with two decimal places. Return NONE if there are no beats. Return only the list.",
}

# Historical short-task wording used by synthetic event-communication runs.
# Reproduction rows should carry their original prompt verbatim.
EVENT_QUESTIONS = {
    "first_beat": "When does the first beat occur? Answer in seconds.",
    "beat_count": "How many beat events occur in this excerpt? Give an integer.",
    "interval_beats": "How many beats occur from 8 seconds up to 12 seconds? Give an integer.",
    "overall_tempo": "Estimate the overall beat rate in BPM from the event sequence.",
    "half_tempos": "Give the first-half and second-half tempo in BPM, in that order.",
    "faster_half": "Which half of the excerpt has the faster beat rate: first or second?",
    "tempo_trajectory": "Is the tempo accelerating, decelerating, or approximately steady?",
    "rhythm_structure": "Briefly describe the beat spacing and downbeat pattern.",
}

SEMANTIC_QUESTION_FAMILIES = {
    "reconstruct": "Return all six fields as JSON.",
    "description": "Describe the tempo and rhythmic pattern in one sentence.",
    "first_tempo": "What is the tempo in the first half, in BPM?",
    "second_tempo": "What is the tempo in the second half, in BPM?",
    "overall_tempo": "What is the overall tempo in BPM?",
    "tempo_category": "Classify the overall tempo as slow, moderate, or fast.",
    "half_categories": "Classify the first and second halves as slow, moderate, or fast.",
    "same_category": "Are the two halves in the same tempo category? Answer yes or no.",
    "faster_half": "Which half is faster? Answer first, second, or equal.",
    "trajectory": "Is the tempo accelerating, steady, or decelerating?",
    "meter": "How many beats are in each bar?",
    "slope": "What is the normalized inter-beat-interval slope?",
    "regularity": "Is the beat timing highly regular or more variable?",
    "logical": "Are both halves either slow or moderate? Answer yes or no.",
    "ordered": "Order the two half-tempo categories from slower to faster.",
    "multi_attribute": "Give the overall tempo category and beats per bar.",
    "conditional": "If the second half is faster, say 'rising'; otherwise say 'not rising'.",
    "format": "Return the first-half and second-half categories separated by a comma.",
    "cross_attribute": "Does the overall tempo category match either half's category? Explain briefly.",
    "counts": "How many beat events occur in the first 8 seconds?",
    "local": "Describe whether the local beat spacing changes across the passage.",
}


def question_for(family: str) -> str:
    if family in QUESTIONS:
        return QUESTIONS[family]
    if family in EVENT_QUESTIONS:
        return EVENT_QUESTIONS[family]
    if family in SEMANTIC_QUESTION_FAMILIES:
        return SEMANTIC_QUESTION_FAMILIES[family]
    raise ValueError(f"unknown historical task family {family!r}; preserve exact wording in the manifest")


def response_for(family: str, events: list[BeatEvent], *, frame_rate_hz: float = 50.0,
                 decimals: int = 2, downbeats_available: bool = True) -> str:
    if family == "beat_list":
        return format_beat_times(events, frame_rate_hz, decimals)
    if family == "downbeat_list":
        if not downbeats_available:
            raise ValueError("cannot train/score downbeat task when labels are unavailable")
        return format_downbeats(events, frame_rate_hz, decimals)
    if family == "joint_list":
        if not downbeats_available:
            raise ValueError("joint beat/downbeat task requires downbeat labels")
        return format_joint(events, frame_rate_hz, decimals)
    raise ValueError(f"no timestamp response formatter for task {family!r}")


def row_events(row: dict, frame_rate_hz: float = 50.0) -> tuple[list[BeatEvent], bool]:
    """Recover crop-relative event labels from one training-manifest row."""
    if "target_frames" in row:
        frames = row["target_frames"]
        downbeats = row.get("target_downbeat_frames")
        if downbeats is None:
            if "beat_values" not in row and "beat_positions" not in row:
                return [BeatEvent(int(frame)) for frame in frames], False
            positions = row.get("beat_values", row.get("beat_positions"))
            downbeats = {frame for frame, position in zip(frames, positions)
                         if int(position) == 1}
        else:
            downbeats = set(downbeats)
        return [BeatEvent(int(frame), int(frame) in downbeats) for frame in frames], True

    times = row.get("beat_times_seconds", row.get("beat_times_s"))
    if times is None:
        raise ValueError(f"row {row.get('recording_id')} lacks beat annotations")
    positions = row.get("beat_values", row.get("beat_positions"))
    events = excerpt_events(
        times, float(row.get("start_s", 0.0)),
        float(row.get("duration_s", 5.0)), frame_rate_hz, positions,
    )
    return events, positions is not None


def row_task(row: dict) -> str:
    return str(row.get("task", "beat_list"))


def row_question(row: dict) -> str:
    return str(row.get("question") or row.get("instruction") or question_for(row_task(row)))


def row_target(row: dict, frame_rate_hz: float = 50.0, decimals: int = 2) -> str:
    """Validate a manifest target against annotations and task formatting."""
    from ..evaluation.parsing import parse_joint_events, parse_timestamp_list

    family = row_task(row)
    if family not in {"beat_list", "downbeat_list", "joint_list"}:
        target = row.get("target_response", row.get("target_text", row.get("target")))
        if target is None:
            raise ValueError(f"row {row.get('recording_id')} lacks a recorded task target")
        return str(target)

    explicit = row.get("target_response")
    has_annotations = any(row.get(key) is not None for key in (
        "target_frames", "beat_times_seconds", "beat_times_s",
    ))
    if not has_annotations:
        if explicit is None:
            raise ValueError(f"row {row.get('recording_id')} lacks event annotations and target")
        duration_s = float(row.get("crop_duration_s", row.get("duration_s", 5.0)))
        parser = parse_joint_events if family == "joint_list" else parse_timestamp_list
        parsed = parser(str(explicit), duration_s=duration_s,
                        frame_rate_hz=frame_rate_hz, eos=True)
        if not parsed.strict_valid:
            raise ValueError(f"precomputed {family} target is malformed for {row.get('recording_id')}")
        return str(explicit)

    events, downbeats_available = row_events(row, frame_rate_hz)
    formatted = response_for(
        family, events, frame_rate_hz=frame_rate_hz, decimals=decimals,
        downbeats_available=downbeats_available,
    )
    if explicit is None:
        return formatted
    explicit = str(explicit)
    # Historical beat formatting used an empty string; unified manifests use NONE.
    if not events and family == "beat_list" and explicit == "NONE":
        return explicit
    if explicit != formatted:
        raise ValueError(
            f"explicit {family} target disagrees with annotation-derived events "
            f"for {row.get('recording_id')}"
        )
    return explicit
