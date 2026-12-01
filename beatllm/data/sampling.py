"""Deterministic corpus-aware, recording-aware crop sampling."""
from __future__ import annotations

from dataclasses import dataclass, field
import random
from typing import Sequence

from ..tasks.beat import BeatEvent, excerpt_events
from .datasets import RecordingRecord


@dataclass
class CropSampler:
    records: Sequence[RecordingRecord]
    excerpt_seconds: float = 5.0
    frame_rate_hz: float = 50.0
    seed: int = 271127
    corpus_weights: dict[str, float] = field(default_factory=dict)
    prefer_unseen_recordings: bool = False
    rng: random.Random = field(init=False)
    seen_recordings: set[str] = field(default_factory=set)
    seen_crops: set[tuple[str, int]] = field(default_factory=set)
    presentations: int = 0

    def __post_init__(self):
        self.rng = random.Random(self.seed)
        if self.excerpt_seconds <= 0 or self.frame_rate_hz <= 0:
            raise ValueError("excerpt duration and frame rate must be positive")

    def sample(self) -> tuple[RecordingRecord, int, list[BeatEvent]]:
        eligible = [record for record in self.records
                    if record.duration_s >= self.excerpt_seconds]
        if not eligible:
            raise ValueError("no recordings are long enough for the requested crop")
        if self.corpus_weights:
            corpora = sorted({r.corpus for r in eligible})
            weights = [self.corpus_weights.get(c, 0.0) for c in corpora]
            if not any(w > 0 for w in weights):
                raise ValueError("corpus weights assign zero mass to every available corpus")
            corpus = self.rng.choices(corpora, weights=weights, k=1)[0]
            eligible = [r for r in eligible if r.corpus == corpus]
        if self.prefer_unseen_recordings:
            unseen = [r for r in eligible if r.recording_id not in self.seen_recordings]
            if unseen:
                eligible = unseen
        record = self.rng.choice(eligible)
        max_frame = int((record.duration_s - self.excerpt_seconds) * self.frame_rate_hz)
        start = self.rng.randint(0, max(0, max_frame))
        positions = record.beat_positions
        events = excerpt_events(record.beat_times_s, start / self.frame_rate_hz,
                                self.excerpt_seconds, self.frame_rate_hz, positions)
        self.presentations += 1
        self.seen_recordings.add(record.recording_id)
        self.seen_crops.add((record.recording_id, start))
        return record, start, events

    def state_dict(self) -> dict:
        return {"rng_state": self.rng.getstate(), "seen_recordings": sorted(self.seen_recordings),
                "seen_crops": sorted([list(x) for x in self.seen_crops]),
                "presentations": self.presentations}

    def load_state_dict(self, state: dict) -> None:
        self.rng.setstate(state["rng_state"])
        self.seen_recordings = set(state["seen_recordings"])
        self.seen_crops = {(str(a), int(b)) for a, b in state["seen_crops"]}
        self.presentations = int(state["presentations"])


@dataclass
class ManifestExampleSampler:
    """Sample among precomputed crop/task rows with corpus and task balance."""

    examples: Sequence[dict]
    seed: int = 271127
    corpus_weights: dict[str, float] = field(default_factory=dict)
    task_weights: dict[str, float] = field(default_factory=dict)
    rng: random.Random = field(init=False)
    presentations: int = 0
    seen_recordings: set[str] = field(default_factory=set)
    seen_crops: set[tuple[str, int]] = field(default_factory=set)

    def __post_init__(self):
        self.rng = random.Random(self.seed)
        if not self.examples:
            raise ValueError("training manifest contains no examples")

    def sample(self) -> dict:
        available_tasks = sorted({str(row.get("task", "beat_list")) for row in self.examples})
        task = self.rng.choices(available_tasks,
                                [self.task_weights.get(t, 1.0) for t in available_tasks], k=1)[0]
        pool = [row for row in self.examples if str(row.get("task", "beat_list")) == task]
        corpora = sorted({str(row["corpus"]) for row in pool})
        corpus = self.rng.choices(corpora,
                                  [self.corpus_weights.get(c, 1.0) for c in corpora], k=1)[0]
        row = self.rng.choice([x for x in pool if str(x["corpus"]) == corpus])
        self.presentations += 1
        self.seen_recordings.add(str(row["recording_id"]))
        self.seen_crops.add((str(row["recording_id"]), int(row["start_frame"])))
        return row

    def sample_index(self, index: int) -> dict:
        """Replay one predeclared manifest row while tracking exposure state."""
        if not 0 <= index < len(self.examples):
            raise IndexError(f"fixed schedule index {index} outside manifest")
        row = self.examples[index]
        self.presentations += 1
        self.seen_recordings.add(str(row["recording_id"]))
        self.seen_crops.add((str(row["recording_id"]), int(row["start_frame"])))
        return row

    def state_dict(self) -> dict:
        return {"rng_state": self.rng.getstate(), "presentations": self.presentations,
                "seen_recordings": sorted(self.seen_recordings),
                "seen_crops": sorted([list(x) for x in self.seen_crops])}

    def load_state_dict(self, state: dict) -> None:
        self.rng.setstate(state["rng_state"])
        self.presentations = int(state["presentations"])
        self.seen_recordings = set(state["seen_recordings"])
        self.seen_crops = {(str(r), int(f)) for r, f in state["seen_crops"]}

