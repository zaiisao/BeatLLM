#!/usr/bin/env python3
"""Expand fixed crop manifests into annotation-derived unified-task rows.

The script is CPU-only. It reads Beat This annotations and existing crop
manifests; it never reads audio, feature caches, training checkpoints, or test
data. Empty event sequences are valid labels only when the relevant annotation
is available. Rows for unavailable tasks are omitted rather than fabricated.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import statistics
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from beatllm.data.datasets import parse_annotation_file
from beatllm.tasks import excerpt_events


TASKS = ("beat_list", "downbeat_list", "joint_list", "overall_tempo",
         "beats_per_complete_bar")
FRAME_RATE = 50


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def read_rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def annotation_path(root: Path, recording_id: str) -> Path:
    corpus, separator, name = recording_id.partition("/")
    if not separator or not corpus or not name or "/" in name:
        raise ValueError(f"expected corpus/recording_id, got {recording_id!r}")
    return root / corpus / "annotations" / "beats" / f"{name}.beats"


def crop_labels(row: dict, source: Path) -> dict:
    ann = parse_annotation_file(source)
    start_s = float(row["start_s"])
    duration_s = float(row.get("duration_s", row.get("crop_duration_s", 5.0)))
    events = excerpt_events(ann.beat_times_s, start_s, duration_s,
                            FRAME_RATE, ann.positions)
    frames = [event.frame for event in events]
    base_frames = row.get("target_frames")
    if base_frames is not None and [int(frame) for frame in base_frames] != frames:
        raise ValueError(
            f"annotation/crop mismatch at {row['recording_id']} frame {row['start_frame']}: "
            f"manifest={base_frames}, annotation={frames}")

    db_indices = [index for index, event in enumerate(events) if event.downbeat]
    db_frames = [events[index].frame for index in db_indices]
    family_targets: dict[str, str] = {
        "beat_list": ", ".join(f"{frame / FRAME_RATE:.2f}" for frame in frames) or "NONE"
    }
    if ann.downbeats_available:
        family_targets["downbeat_list"] = ", ".join(
            f"{frame / FRAME_RATE:.2f}" for frame in db_frames) or "NONE"
        family_targets["joint_list"] = "\n".join(
            f"{event.frame / FRAME_RATE:.2f}: {'DB' if event.downbeat else 'B'}"
            for event in events) or "NONE"

    # Overall tempo is defined as 60 / median adjacent annotated beat interval,
    # computed from the same 20 ms crop-relative frame sequence as event targets.
    # Require at least four events (three intervals); do not infer missing beats.
    if len(frames) >= 4:
        intervals = [right - left for left, right in zip(frames, frames[1:])]
        if all(interval > 0 for interval in intervals):
            median_interval_frames = statistics.median(intervals)
            bpm = 60.0 * FRAME_RATE / median_interval_frames
            family_targets["overall_tempo"] = f"{bpm:.1f}"

    # A complete bar is a pair of consecutive annotated downbeats both inside
    # this crop. Count beat rows in [left downbeat, right downbeat), preserving
    # variable bar lengths and excluding partial bars at crop boundaries.
    if ann.downbeats_available and len(db_frames) >= 2:
        complete_bars = [right - left for left, right in zip(db_indices, db_indices[1:])]
        family_targets["beats_per_complete_bar"] = ", ".join(map(str, complete_bars))

    return {"events": events, "targets": family_targets,
            "downbeat_labels_available": ann.downbeats_available}


def expand(rows: list[dict], split: str, root: Path) -> tuple[list[dict], Counter]:
    expanded: list[dict] = []
    coverage: Counter = Counter()
    for row in rows:
        source = annotation_path(root, str(row["recording_id"]))
        if not source.is_file():
            raise FileNotFoundError(source)
        labels = crop_labels(row, source)
        for task in TASKS:
            coverage[(str(row["corpus"]).lower(), task, "eligible")] += 1
            target = labels["targets"].get(task)
            if target is None:
                coverage[(str(row["corpus"]).lower(), task, "ineligible")] += 1
                continue
            coverage[(str(row["corpus"]).lower(), task, "included")] += 1
            task_row = dict(row)
            task_row.update({
                "split": split,
                "task": task,
                "target_response": target,
                "question": {
                    "beat_list": "List all beat timestamps in this excerpt in ascending order, in seconds to two decimal places. Return only the list, or NONE if there are no beats.",
                    "downbeat_list": "List all downbeat timestamps in this excerpt in ascending order, in seconds to two decimal places. Return only the list, or NONE if there are no downbeats.",
                    "joint_list": "List all beat timestamps in chronological order, tagging each as DB for a downbeat or B otherwise. Use seconds to two decimal places; return NONE if empty.",
                    "overall_tempo": "What is the overall beat tempo in BPM? Give one decimal place.",
                    "beats_per_complete_bar": "For each complete bar fully inside this excerpt, list its number of annotated beats in chronological order. A complete bar lies between consecutive downbeats in the excerpt. Return only the counts.",
                }[task],
                "target_frames": [event.frame for event in labels["events"]],
                "target_downbeat_frames": [event.frame for event in labels["events"] if event.downbeat]
                    if labels["downbeat_labels_available"] else None,
                "target_frame_rate_hz": FRAME_RATE,
                "target_annotation_sha256": sha256(source),
                "downbeat_labels_available": labels["downbeat_labels_available"],
                "target_definition": {
                    "beat_list": "all annotated beat rows inside crop; crop-relative 20ms frames",
                    "downbeat_list": "rows whose Beat This metrical position is 1; crop-relative 20ms frames",
                    "joint_list": "all beat rows tagged DB iff position is 1, else B; crop-relative 20ms frames",
                    "overall_tempo": "60 divided by median adjacent annotated beat interval; one decimal BPM; at least four events",
                    "beats_per_complete_bar": "beat-row count between each consecutive in-crop downbeat pair [left,right); partial bars omitted",
                }[task],
            })
            if task in {"overall_tempo", "beats_per_complete_bar"}:
                # These QA labels need no event-time sidecar; only the target
                # response remains available to the training objective.
                task_row.pop("target_frames", None)
                task_row.pop("target_downbeat_frames", None)
            expanded.append(task_row)
    return expanded, coverage


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training-manifest", type=Path, required=True)
    parser.add_argument("--development-manifest", type=Path, required=True)
    parser.add_argument("--annotations-root", type=Path,
                        default=Path("external/beat-this-annotations"))
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    output_files = [args.output_dir / f"{split}.jsonl" for split in ("train", "development")]
    output_files += [args.output_dir / "coverage.json"]
    existing = [str(path) for path in output_files if path.exists()]
    if existing:
        raise FileExistsError(f"refusing to overwrite {existing}")

    train_rows = read_rows(args.training_manifest)
    dev_rows = read_rows(args.development_manifest)
    for split, rows in (("train", train_rows), ("development", dev_rows)):
        if any(str(row.get("corpus", "")).lower() == "gtzan" for row in rows):
            raise ValueError("GTZAN is sealed and excluded from this dataset builder")
        if any(str(row.get("split", split)).lower() not in {split, "dev" if split == "development" else split} for row in rows):
            raise ValueError(f"{split} input manifest contains rows from another split")
    train, train_coverage = expand(train_rows, "train", args.annotations_root)
    dev, dev_coverage = expand(dev_rows, "development", args.annotations_root)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for path, rows in ((output_files[0], train), (output_files[1], dev)):
        path.write_text("".join(json.dumps(row, sort_keys=True, separators=(",", ":")) + "\n"
                                     for row in rows))

    def stringify(counter: Counter) -> dict:
        return {"/".join(key): value for key, value in sorted(counter.items())}

    coverage = {
        "schema_version": "beatllm.unified_task_manifest.v1",
        "training_manifest_sha256": sha256(args.training_manifest),
        "development_manifest_sha256": sha256(args.development_manifest),
        "training_rows": len(read_rows(args.training_manifest)),
        "development_rows": len(read_rows(args.development_manifest)),
        "expanded_training_task_rows": len(train),
        "expanded_development_task_rows": len(dev),
        "tasks": list(TASKS),
        "model_input_allowlist": [
            "recording_id", "feature_cache", "feature_cache_format", "feature_version",
            "feature_context_scope", "duration_s", "crop_duration_s", "task",
            "question", "instruction",
        ],
        "input_supervision_boundary": (
            "Training/evaluation call model_input_row() before feature loading; it retains only the listed "
            "feature metadata and question fields. Annotation-derived target_frames, target_downbeat_frames, "
            "target_response, and provenance fields are not passed to the adapter or Qwen. The target text is "
            "used only as autoregressive supervision."
        ),
        "loss_weighting_note": (
            "BeatLLM computes mean cross-entropy over response tokens within each example. A fixed equal-task "
            "schedule gives each family equal example/update frequency, not equal total target-token count; "
            "log per-family target tokens and NLL."
        ),
        "task_definitions": {
            "overall_tempo": "median adjacent annotated beat interval, at least four in-crop events, one-decimal BPM; no tempo canonicalization",
            "beats_per_complete_bar": "for every pair of consecutive in-crop position-1 downbeats, count beat rows in [left,right); partial bars excluded; variable counts retained",
            "unavailable": "task row omitted; no fabricated NONE label",
            "valid_empty_event_list": "target_response=NONE only when the applicable annotation exists and contains no events in the crop",
        },
        "train_coverage": stringify(train_coverage),
        "development_coverage": stringify(dev_coverage),
        "training_output_sha256": sha256(output_files[0]),
        "development_output_sha256": sha256(output_files[1]),
        "limitations": [
            "This is label/task coverage only; it does not certify feature-cache coordinate correctness.",
            "The input crop manifests and their sample-selection provenance are inherited unchanged.",
            "Development annotations are used only to construct evaluation targets and eligibility, never model inputs.",
            "For non-beat tasks target_frames are removed, but all annotation-derived target fields must be stripped by the batch input builder.",
        ],
    }
    output_files[2].write_text(json.dumps(coverage, indent=2) + "\n")
    print(json.dumps({"train_rows": len(train), "development_rows": len(dev),
                      "train_coverage": coverage["train_coverage"],
                      "development_coverage": coverage["development_coverage"],
                      "outputs": [str(path) for path in output_files]}, indent=2))


if __name__ == "__main__":
    main()
