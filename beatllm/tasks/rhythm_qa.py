"""Historically used short rhythmic-question templates."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

from .beat import BeatEvent, format_beat_times
from .downbeat import format_downbeats
from .joint import format_joint


@dataclass(frozen=True)
class RhythmQuestion:
    family: str
    question: str
    target: str
    metadata: Mapping[str, str] | None = None


QUESTIONS = {
    "beat_list": "Return every beat time in this five-second excerpt as an ascending comma-separated list of seconds with two decimal places. Return only the list.",
    "downbeat_list": "Return every downbeat time in this five-second excerpt as an ascending comma-separated list of seconds with two decimal places. If there are no downbeats, return NONE. Return only the list.",
    "joint_list": "List every beat in chronological order as timestamp: DB for a downbeat or timestamp: B for an ordinary beat, one event per line, with two decimal places. Return NONE if there are no beats. Return only the list.",
}

# Historical short-task wording used by the synthetic event-communication
# experiments. Rows in reproductions should carry their exact original prompt;
# these are stable defaults, not a paraphrase generator.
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

