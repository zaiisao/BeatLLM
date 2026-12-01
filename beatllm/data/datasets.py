"""Portable JSONL manifests and recording-level split integrity."""
from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any, Iterable

from torch.utils.data import Dataset


SEALED_CORPORA = {"gtzan"}

MODEL_INPUT_FIELDS = (
    "recording_id", "feature_cache", "feature_cache_format", "feature_version",
    "feature_context_scope", "duration_s", "crop_duration_s", "task", "question", "instruction",
)


def model_input_row(row: dict[str, Any]) -> dict[str, Any]:
    """Allowlist feature metadata and instruction; exclude all annotation targets."""
    return {field: row[field] for field in MODEL_INPUT_FIELDS if field in row}


@dataclass(frozen=True)
class RecordingRecord:
    recording_id: str
    corpus: str
    split: str
    fold: int | None
    duration_s: float
    audio_path: str | None = None
    spectrogram_path: str | None = None
    spectrogram_key: str | None = None
    annotation_path: str | None = None
    beat_times_s: tuple[float, ...] = ()
    beat_positions: tuple[int, ...] | None = None
    metadata: dict[str, Any] | None = None


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    """Read an explicit manifest. The caller must supply train/dev-only paths."""
    rows = []
    with Path(path).open() as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"invalid JSONL at {path}:{line_number}") from exc
            if not isinstance(row, dict):
                raise ValueError(f"expected an object at {path}:{line_number}")
            rows.append(row)
    return rows


def records_from_rows(rows: Iterable[dict[str, Any]], *, allowed_splits: set[str],
                      include_sealed: bool = False) -> list[RecordingRecord]:
    """Validate rows and construct only explicitly permitted split records."""
    records = []
    for row in rows:
        corpus = str(row["corpus"]).lower()
        split = str(row["split"]).lower()
        if corpus in SEALED_CORPORA and not include_sealed:
            raise ValueError("GTZAN is sealed and cannot be loaded by this pipeline")
        if split not in allowed_splits:
            raise ValueError(f"manifest contains disallowed split {split!r}")
        beat_times = tuple(float(x) for x in row.get("beat_times_seconds", row.get("beat_times_s", ())))
        raw_positions = row.get("beat_values", row.get("beat_positions"))
        positions = tuple(int(x) for x in raw_positions) if raw_positions is not None else None
        if positions is not None and len(positions) != len(beat_times):
            raise ValueError(f"beat position count mismatch for {row.get('recording_id')}")
        records.append(RecordingRecord(
            recording_id=str(row["recording_id"]), corpus=corpus, split=split,
            fold=None if row.get("fold") is None else int(row["fold"]),
            duration_s=float(row["duration_s"]), audio_path=row.get("audio_path"),
            spectrogram_path=row.get("spectrogram_archive", row.get("spectrogram_path")),
            spectrogram_key=row.get("spectrogram_key"), annotation_path=row.get("annotation_path"),
            beat_times_s=beat_times, beat_positions=positions,
            metadata={k: v for k, v in row.items() if k not in {
                "beat_times_seconds", "beat_times_s", "beat_values", "beat_positions"}}))
    ids = [record.recording_id for record in records]
    if len(ids) != len(set(ids)):
        raise ValueError("manifest contains duplicate recording IDs")
    return records


def assert_recording_split_isolation(*partitions: Iterable[RecordingRecord]) -> None:
    seen: dict[str, int] = {}
    for index, records in enumerate(partitions):
        for record in records:
            if record.recording_id in seen:
                raise ValueError(f"recording {record.recording_id!r} appears in partitions {seen[record.recording_id]} and {index}")
            seen[record.recording_id] = index


class ManifestDataset(Dataset):
    """Small metadata dataset; audio/features remain external to Git."""

    def __init__(self, records: list[RecordingRecord]):
        self.records = records

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> RecordingRecord:
        return self.records[index]

