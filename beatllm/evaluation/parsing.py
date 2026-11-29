"""Strict and recoverable parsers for timestamp and typed joint-event outputs."""
from __future__ import annotations

from dataclasses import dataclass
import re
import math


_NUMBER = re.compile(r"(?<![\w.])[-+]?\d+(?:\.\d{1,3})?(?![\w.])")
_STRICT_NUMBER = re.compile(r"\d+\.\d{2}")
_JOINT_LINE = re.compile(r"^\s*([-+]?\d+\.\d{2})\s*:\s*(DB|B)\s*$")


@dataclass(frozen=True)
class ParsedTimestampList:
    raw: str
    recoverable_frames: tuple[int, ...]
    raw_frames: tuple[int, ...]
    out_of_range_frames: tuple[int, ...]
    duplicate_frames: tuple[int, ...]
    eos: bool
    strict_valid: bool
    malformed: bool
    truncated: bool
    empty_marker: bool


def parse_timestamp_list(text: str, *, duration_s: float, frame_rate_hz: float = 50.0,
                         eos: bool = False, empty_marker: str = "NONE") -> ParsedTimestampList:
    """Recover complete numeric events without sorting/repairing strict output.

    Recoverable events are independently parsed, bounded to `[0,duration)`,
    sorted, then exact frame duplicates are collapsed. Strict validity requires
    an exact list grammar, EOS, in-range values, chronological order, unique
    events, and frame-grid-aligned values.
    """
    stripped = text.strip()
    empty = stripped.upper() == empty_marker.upper()
    if empty:
        return ParsedTimestampList(text, (), (), (), (), eos,
                                   bool(eos), False, not eos, True)
    matches = list(_NUMBER.finditer(text))
    parsed_times = [float(match.group(0)) for match in matches]
    raw_frames = tuple(math.floor(time_s * frame_rate_hz + 0.5) for time_s in parsed_times)
    in_range = [(time_s, frame) for time_s, frame in zip(parsed_times, raw_frames)
                if 0 <= time_s < duration_s]
    out_of_range = tuple(frame for time_s, frame in zip(parsed_times, raw_frames)
                         if not (0 <= time_s < duration_s))
    ordered_frames = [frame for _, frame in in_range]
    unique_sorted = tuple(sorted(set(ordered_frames)))
    duplicate_frames = tuple(sorted({frame for frame in ordered_frames
                                     if ordered_frames.count(frame) > 1}))
    strict_grammar = bool(_STRICT_NUMBER.fullmatch(stripped) or
                          re.fullmatch(r"\d+\.\d{2}(?:\s*,\s*\d+\.\d{2})+", stripped))
    exact_timestamps = [float(m.group(0)) for m in _STRICT_NUMBER.finditer(stripped)]
    strict_frames = [math.floor(t * frame_rate_hz + 0.5) for t in exact_timestamps]
    aligned = all(abs(frame / frame_rate_hz - t) <= 1e-8
                  for frame, t in zip(strict_frames, exact_timestamps))
    bounded = all(0 <= t < duration_s for t in exact_timestamps)
    strict_valid = (strict_grammar and eos and aligned and bounded and
                    strict_frames == sorted(strict_frames) and len(strict_frames) == len(set(strict_frames)))
    malformed = not strict_grammar
    return ParsedTimestampList(text, unique_sorted, raw_frames, out_of_range,
                               duplicate_frames, eos, strict_valid, malformed,
                               not eos, False)


@dataclass(frozen=True)
class ParsedJointEvents:
    raw: str
    recoverable_beats: tuple[int, ...]
    recoverable_downbeats: tuple[int, ...]
    strict_valid: bool
    eos: bool
    malformed: bool
    truncated: bool
    out_of_range: tuple[int, ...]
    duplicates: tuple[int, ...]


def parse_joint_events(text: str, *, duration_s: float, frame_rate_hz: float = 50.0,
                       eos: bool = False, empty_marker: str = "NONE") -> ParsedJointEvents:
    stripped = text.strip()
    if stripped.upper() == empty_marker.upper():
        return ParsedJointEvents(text, (), (), eos, eos, False, not eos, (), ())
    lines = [line for line in stripped.splitlines() if line.strip()]
    parsed = []
    malformed = False
    for line in lines:
        match = _JOINT_LINE.fullmatch(line)
        if match is None:
            malformed = True
            continue
        t, kind = float(match.group(1)), match.group(2)
        frame = math.floor(t * frame_rate_hz + 0.5)
        parsed.append((t, frame, kind))
    in_range = [(t, frame, kind) for t, frame, kind in parsed if 0 <= t < duration_s]
    out_range = tuple(frame for t, frame, _ in parsed if not (0 <= t < duration_s))
    beats_raw = [frame for _, frame, _ in in_range]
    down_raw = [frame for _, frame, kind in in_range if kind == "DB"]
    duplicates = tuple(sorted({f for f in beats_raw if beats_raw.count(f) > 1}))
    strict_sequence = [(t, frame, kind) for t, frame, kind in parsed]
    strict = (not malformed and len(parsed) == len(lines) and eos and not out_range and
              [x[1] for x in strict_sequence] == sorted(x[1] for x in strict_sequence) and
              len(beats_raw) == len(set(beats_raw)))
    return ParsedJointEvents(text, tuple(sorted(set(beats_raw))),
                             tuple(sorted(set(down_raw))), strict, eos, malformed,
                             not eos, out_range, duplicates)

