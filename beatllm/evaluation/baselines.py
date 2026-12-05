"""Native and record-independent rhythmic references."""
from __future__ import annotations

from collections import Counter
from typing import Sequence

import numpy as np

from .metrics import event_metrics


def median_grid(training_events: Sequence[Sequence[int]], *,
                duration_frames: int = 250) -> dict[str, int]:
    """Build the historical first-beat / interval / count training median grid."""
    first = [events[0] for events in training_events if events]
    intervals = [np.diff(events) for events in training_events if len(events) > 1]
    counts = [len(events) for events in training_events if events]
    if not first or not intervals or not counts:
        raise ValueError("training panel lacks enough events for a median grid")
    return {"first_frame": int(np.median(first)),
            "interval_frames": max(1, int(np.median(np.concatenate(intervals)))),
            "count": int(np.floor(np.median(counts) + 0.5)),
            "duration_frames": int(duration_frames)}


def predict_grid(parameters: dict[str, int]) -> list[int]:
    return [parameters["first_frame"] + i * parameters["interval_frames"]
            for i in range(parameters["count"])
            if parameters["first_frame"] + i * parameters["interval_frames"] < parameters["duration_frames"]]


def score_native_beat_mask(activations: Sequence[float], threshold: float = 0.5,
                           min_gap_frames: int = 0, *, inclusive: bool = False) -> list[int]:
    """Historical native local-maximum decoder, distinct from structured Viterbi."""
    a = np.asarray(activations)
    above = (lambda value: value >= threshold) if inclusive else (lambda value: value > threshold)
    candidates = [i for i in range(1, len(a) - 1)
                  if a[i] >= a[i - 1] and a[i] > a[i + 1] and above(a[i])]
    kept = []
    for index in sorted(candidates, key=lambda i: (-a[i], i)):
        if all(abs(index - other) >= min_gap_frames for other in kept):
            kept.append(index)
    return sorted(kept)

