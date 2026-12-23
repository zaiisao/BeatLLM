"""Annotation-derived questions and answers for the main five tasks."""
import math
from statistics import median


QUESTIONS = {
    "beat_list": "List all beat timestamps in this excerpt in ascending order, in seconds to two decimal places. Return only the list, or NONE if there are no beats.",
    "downbeat_list": "List all downbeat timestamps in this excerpt in ascending order, in seconds to two decimal places. Return only the list, or NONE if there are no downbeats.",
    "joint_list": "List all beat timestamps in chronological order, tagging each as DB for a downbeat or B otherwise. Use seconds to two decimal places; return NONE if empty.",
    "overall_tempo": "What is the overall beat tempo in BPM? Give one decimal place.",
    "beats_per_complete_bar": "For each complete bar fully inside this excerpt, list its number of annotated beats in chronological order. A complete bar lies between consecutive downbeats in the excerpt. Return only the counts.",
}
TRACKING = frozenset(("beat_list", "downbeat_list", "joint_list"))


def quantize(times, frames):
    result = [math.floor(t * 50 + 0.5) for t in times]
    return [f for f in result if 0 <= f < frames]


def targets(beats, downbeats, frames):
    """None for an unannotated downbeat stream; [] means annotated but empty."""
    b = quantize(beats, frames)
    result = {"beat_list": ", ".join(f"{f/50:.2f}" for f in b) or "NONE"}
    if downbeats is not None:
        db = set(quantize(downbeats, frames))
        if not db.issubset(b):
            raise ValueError("Downbeats must be a subset of beats")
        result["downbeat_list"] = ", ".join(f"{f/50:.2f}" for f in sorted(db)) or "NONE"
        result["joint_list"] = "\n".join(f"{f/50:.2f}: {'DB' if f in db else 'B'}" for f in b) or "NONE"
        indices = [i for i, f in enumerate(b) if f in db]
        if len(indices) >= 2:
            result["beats_per_complete_bar"] = ", ".join(str(y-x) for x, y in zip(indices, indices[1:]))
    intervals = [y-x for x, y in zip(b, b[1:])]
    if len(b) >= 4 and min(intervals) > 0:
        result["overall_tempo"] = f"{3000 / median(intervals):.1f}"
    return result
