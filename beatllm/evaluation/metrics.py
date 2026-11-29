"""Integer-frame event matching and paired recording bootstrap metrics."""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Iterable, Mapping, Sequence

import numpy as np


@dataclass(frozen=True)
class EventScore:
    precision: float
    recall: float
    f1: float
    matches: int
    n_predicted: int
    n_reference: int
    timing_errors_frames: tuple[int, ...]

    @property
    def timing_mae_frames(self) -> float | None:
        return float(np.mean(self.timing_errors_frames)) if self.timing_errors_frames else None


def tolerance_frames(tolerance_ms: float, frame_rate_hz: float = 50.0) -> int:
    """Largest integer frame offset not exceeding a time tolerance."""
    if tolerance_ms < 0 or frame_rate_hz <= 0:
        raise ValueError("invalid tolerance or frame rate")
    return math.floor(tolerance_ms * frame_rate_hz / 1000.0 + 1e-12)


def match_events_frames(reference: Sequence[int], predicted: Sequence[int],
                        tolerance: int) -> EventScore:
    """Maximum-cardinality monotone event matching; ties minimize total error."""
    if tolerance < 0:
        raise ValueError("tolerance must be nonnegative")
    ref = sorted(int(x) for x in reference)
    pred = sorted(int(x) for x in predicted)
    # Each DP value is (number of matches, negative total absolute error,
    # matched error tuple). Lexicographic comparison prefers more matches,
    # then lower aggregate timing error.
    dp: list[list[tuple[int, int, tuple[int, ...]]]] = [
        [(0, 0, ()) for _ in range(len(ref) + 1)] for _ in range(len(pred) + 1)]
    for i in range(1, len(pred) + 1):
        for j in range(1, len(ref) + 1):
            choices = [dp[i - 1][j], dp[i][j - 1]]
            error = abs(pred[i - 1] - ref[j - 1])
            if error <= tolerance:
                prev = dp[i - 1][j - 1]
                choices.append((prev[0] + 1, prev[1] - error, prev[2] + (error,)))
            dp[i][j] = max(choices, key=lambda x: (x[0], x[1]))
    n = dp[-1][-1][0]
    precision = n / len(pred) if pred else (1.0 if not ref else 0.0)
    recall = n / len(ref) if ref else (1.0 if not pred else 0.0)
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return EventScore(precision, recall, f1, n, len(pred), len(ref), dp[-1][-1][2])


def event_metrics(reference: Sequence[int], predicted: Sequence[int], *,
                  frame_rate_hz: float = 50.0,
                  tolerances_ms: Sequence[int] = (20, 50, 70)) -> dict[int, EventScore]:
    return {ms: match_events_frames(reference, predicted,
                                    tolerance_frames(ms, frame_rate_hz))
            for ms in tolerances_ms}


def paired_recording_bootstrap(a: Mapping[str, float], b: Mapping[str, float], *,
                               n_bootstrap: int = 10000, seed: int = 271127,
                               confidence: float = 0.95) -> dict:
    """Paired bootstrap of `a-b`, resampling recording IDs as clusters."""
    ids = sorted(set(a) & set(b))
    if not ids:
        raise ValueError("no paired recording IDs")
    differences = np.asarray([float(a[i]) - float(b[i]) for i in ids])
    rng = np.random.default_rng(seed)
    samples = rng.integers(0, len(ids), size=(n_bootstrap, len(ids)))
    means = differences[samples].mean(axis=1)
    alpha = (1 - confidence) / 2
    return {"n_recordings": len(ids), "mean_difference": float(differences.mean()),
            "ci": [float(np.quantile(means, alpha)), float(np.quantile(means, 1 - alpha))],
            "improved": int(np.sum(differences > 0)),
            "worsened": int(np.sum(differences < 0)),
            "unchanged": int(np.sum(differences == 0))}


def exact_sequence_accuracy(references: Iterable[Sequence[int]],
                            predictions: Iterable[Sequence[int]]) -> float:
    pairs = list(zip(references, predictions))
    if not pairs:
        return float("nan")
    return float(np.mean([list(a) == list(b) for a, b in pairs]))

