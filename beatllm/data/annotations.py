"""Read Beat This style timestamp/position annotations without repairing them."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np


@dataclass(frozen=True)
class RhythmAnnotations:
    beat_times_s: tuple[float, ...]
    positions: tuple[int, ...] | None
    provenance: str

    @property
    def downbeats_available(self) -> bool:
        return self.positions is not None


def parse_annotation_file(path: str | Path, *, delimiter: str | None = None,
                          downbeat_position: int = 1) -> RhythmAnnotations:
    """Parse rows containing seconds and optionally metrical position.

    Lines beginning with `#` are ignored. A one-column file means beat-only
    annotation; a two-or-more-column file means position labels are available.
    The parser never infers missing downbeats or repairs event timing.
    """
    path = Path(path)
    rows: list[list[float]] = []
    for line_number, raw in enumerate(path.read_text().splitlines(), 1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.replace(",", " ").split(delimiter) if delimiter else line.replace(",", " ").split()
        try:
            values = [float(part.strip()) for part in parts if part.strip()]
        except ValueError as exc:
            raise ValueError(f"invalid annotation value at {path}:{line_number}") from exc
        if len(values) not in (1, 2):
            raise ValueError(f"expected one or two columns at {path}:{line_number}")
        if not np.isfinite(values).all():
            raise ValueError(f"non-finite annotation at {path}:{line_number}")
        rows.append(values)
    has_positions = bool(rows) and len(rows[0]) == 2
    if rows and any((len(row) == 2) != has_positions for row in rows):
        raise ValueError(f"mixed beat-only and metrical rows in {path}")
    times = tuple(row[0] for row in rows)
    if has_positions and any(not float(row[1]).is_integer() for row in rows):
        raise ValueError(f"metrical positions must be integers in {path}")
    positions = tuple(int(row[1]) for row in rows) if has_positions else None
    annotations = RhythmAnnotations(times, positions, str(path))
    validate_annotation(annotations)
    return annotations


def validate_annotation(annotations: RhythmAnnotations) -> None:
    if any(b < a for a, b in zip(annotations.beat_times_s, annotations.beat_times_s[1:])):
        raise ValueError("annotation timestamps must be nondecreasing")
    if annotations.positions is not None:
        if len(annotations.positions) != len(annotations.beat_times_s):
            raise ValueError("position labels and event times differ in length")
        if any(position < 1 for position in annotations.positions):
            raise ValueError("metrical positions are one-based positive integers")

