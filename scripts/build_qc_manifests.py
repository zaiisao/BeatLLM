#!/usr/bin/env python3
"""Build shared 250-update training mixture and recording-disjoint relational eval panel."""
from __future__ import annotations

from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import random

from beatllm.data.datasets import parse_annotation_file, read_jsonl
from beatllm.tasks import excerpt_events, quantize_time

SEED = 20261218
TRAIN_SRC = Path(
    "/disk3/jaehoon/BeatLLM-migration/length-agnostic-temporal-grounding/"
    "research/extended_duration_training/manifests/arm_B_train.jsonl"
)
DEV_LONG_DIR = Path("/disk3/jaehoon/BeatLLM-migration/artifacts/long_context_official")
OUT_DIR = Path("experiments/qc_retrieval/manifests")

TRAIN_FORMULATIONS = {
    "first_after": [
        "What is the first beat strictly after {t:.2f} seconds? Give its excerpt-relative timestamp to two decimals, or NONE.",
        "Identify the earliest beat occurring after {t:.2f} seconds, formatted to two decimal places (or NONE).",
        "After {t:.2f} seconds, when does the next beat occur? Return the timestamp to two decimals, or NONE.",
    ],
    "last_before": [
        "Give the last beat strictly before {t:.2f} seconds, to two decimals; answer NONE if there is no such beat.",
        "What is the most recent beat occurring before {t:.2f} seconds? Return two decimals or NONE.",
        "Before {t:.2f} seconds, when was the previous beat? Format to two decimal places, or NONE.",
    ],
    "next_downbeat": [
        "What is the first downbeat strictly after {t:.2f} seconds? Give its excerpt-relative timestamp to two decimals, or NONE.",
        "Identify the next downbeat occurring after {t:.2f} seconds, formatted to two decimal places (or NONE).",
        "After {t:.2f} seconds, when does the next downbeat occur? Return the timestamp to two decimals, or NONE.",
    ],
    "previous_downbeat": [
        "Give the last downbeat strictly before {t:.2f} seconds, to two decimals; answer NONE if there is no such downbeat.",
        "What is the most recent downbeat before {t:.2f} seconds? Return two decimals or NONE.",
        "Before {t:.2f} seconds, when was the previous downbeat? Format to two decimal places, or NONE.",
    ],
    "nearest_downbeat": [
        "Which downbeat is nearest to {t:.2f} seconds? Return its timestamp to two decimals, or NONE.",
        "Find the downbeat closest in time to {t:.2f} seconds, formatted to two decimal places (or NONE).",
        "At {t:.2f} seconds, what is the nearest downbeat timestamp? Answer to two decimals or NONE.",
    ],
}

HELDOUT_FORMULATIONS = {
    "first_after": "State the timestamp of the first beat following {t:.2f}s (two decimal places, or NONE).",
    "last_before": "State the timestamp of the last beat preceding {t:.2f}s (two decimal places, or NONE).",
    "next_downbeat": "State the timestamp of the first downbeat following {t:.2f}s (two decimal places, or NONE).",
    "previous_downbeat": "State the timestamp of the last downbeat preceding {t:.2f}s (two decimal places, or NONE).",
    "nearest_downbeat": "State the timestamp of the downbeat closest to {t:.2f}s (two decimal places, or NONE).",
}

STANDARD_TASKS = [
    "beat_list",
    "downbeat_list",
    "joint_list",
    "beats_per_complete_bar",
    "overall_tempo",
]
RELATIONAL_TASKS = [
    "first_after",
    "last_before",
    "next_downbeat",
    "previous_downbeat",
    "nearest_downbeat",
]


def _compute_relational_target(
    task: str,
    t_ref: float,
    beat_times_s: list[float],
    downbeat_times_s: list[float],
) -> str:
    ref_frame = quantize_time(t_ref, 50.0)
    ref_q = ref_frame / 50.0
    if task == "first_after":
        cands = [t for t in beat_times_s if t > ref_q + 1e-6]
        return f"{min(cands):.2f}" if cands else "NONE"
    if task == "last_before":
        cands = [t for t in beat_times_s if t < ref_q - 1e-6]
        return f"{max(cands):.2f}" if cands else "NONE"
    if task == "next_downbeat":
        cands = [t for t in downbeat_times_s if t > ref_q + 1e-6]
        return f"{min(cands):.2f}" if cands else "NONE"
    if task == "previous_downbeat":
        cands = [t for t in downbeat_times_s if t < ref_q - 1e-6]
        return f"{max(cands):.2f}" if cands else "NONE"
    if task == "nearest_downbeat":
        if not downbeat_times_s:
            return "NONE"
        best = min(downbeat_times_s, key=lambda t: (abs(t - ref_q), t))
        return f"{best:.2f}"
    raise ValueError(task)


def _crop_events_from_row(row: dict, ann_cache: dict) -> tuple[list[float], list[float]]:
    if "target_frames" in row:
        frames = [int(x) for x in row["target_frames"]]
        down_frames = set(int(x) for x in row.get("target_downbeat_frames", []))
        beats = [f / 50.0 for f in frames]
        downs = [f / 50.0 for f in frames if f in down_frames]
        return beats, downs
    ann_path = row["annotation_path"]
    if ann_path not in ann_cache:
        ann_cache[ann_path] = parse_annotation_file(ann_path)
    ann = ann_cache[ann_path]
    events = excerpt_events(
        ann.beat_times_s,
        float(row["start_s"]),
        float(row.get("crop_duration_s", row["duration_s"])),
        frame_rate_hz=50.0,
        downbeat_positions=ann.positions,
    )
    beats = [e.frame / 50.0 for e in events]
    downs = [e.frame / 50.0 for e in events if e.downbeat]
    return beats, downs


def _sample_ref_time(rng: random.Random, duration_s: float, force_edge: str | None = None) -> float:
    max_frame = int(round(duration_s * 50)) - 1
    if force_edge == "late":
        frame = rng.randint(max(0, max_frame - 25), max_frame)
    elif force_edge == "early":
        frame = rng.randint(0, min(max_frame, 25))
    else:
        frame = rng.randint(0, max_frame)
    return frame / 50.0


def build_train_250(rng: random.Random, ann_cache: dict) -> list[dict]:
    src_rows = [
        r for r in read_jsonl(TRAIN_SRC)
        if r.get("split") == "train"
        and r.get("downbeat_labels_available", True)
        and Path(r["feature_cache"]).exists()
    ]
    by_task = defaultdict(list)
    for r in src_rows:
        by_task[r["task"]].append(r)

    selected: list[dict] = []
    # 25 rows for each of the 5 standard tasks
    for task in STANDARD_TASKS:
        pool = list(by_task[task])
        rng.shuffle(pool)
        # Stratify by duration
        by_dur = defaultdict(list)
        for r in pool:
            by_dur[round(float(r.get("crop_duration_s", r["duration_s"])))].append(r)
        picked = []
        durs = sorted(by_dur.keys())
        idx = 0
        while len(picked) < 25:
            d = durs[idx % len(durs)]
            if by_dur[d]:
                picked.append(by_dur[d].pop())
            idx += 1
        selected.extend(picked)

    # Pool of unique crops for the 5 relational tasks (25 each = 125)
    crop_pool = {}
    for r in src_rows:
        key = (r["recording_id"], int(r["start_frame"]), round(float(r.get("crop_duration_s", r["duration_s"])), 2))
        if key not in crop_pool:
            crop_pool[key] = r
    crops_by_dur = defaultdict(list)
    for r in crop_pool.values():
        crops_by_dur[round(float(r.get("crop_duration_s", r["duration_s"])))].append(r)
    for lst in crops_by_dur.values():
        rng.shuffle(lst)

    durs = sorted(crops_by_dur.keys())
    for t_idx, task in enumerate(RELATIONAL_TASKS):
        for i in range(25):
            d = durs[(t_idx * 25 + i) % len(durs)]
            base = crops_by_dur[d][i % len(crops_by_dur[d])]
            dur = float(base.get("crop_duration_s", base["duration_s"]))
            beats, downs = _crop_events_from_row(base, ann_cache)
            # Include ~12% boundary timestamps so NONE targets appear naturally
            edge = None
            if i % 8 == 0 and task in {"first_after", "next_downbeat"}:
                edge = "late"
            elif i % 8 == 1 and task in {"last_before", "previous_downbeat"}:
                edge = "early"
            t_ref = _sample_ref_time(rng, dur, force_edge=edge)
            target = _compute_relational_target(task, t_ref, beats, downs)
            tmpl = TRAIN_FORMULATIONS[task][i % len(TRAIN_FORMULATIONS[task])]
            row = dict(base)
            row["task"] = task
            row["task_family"] = task
            row["question"] = tmpl.format(t=t_ref)
            row["target_response"] = target
            row["reference_time_s"] = t_ref
            row["held_out_formulation"] = False
            row["example_id"] = hashlib.sha256(
                f"{base['recording_id']}|{base['start_frame']}|{dur}|{task}|{t_ref:.2f}|{i}".encode()
            ).hexdigest()[:20]
            selected.append(row)

    rng.shuffle(selected)
    assert len(selected) == 250
    return selected


def build_eval_relational(rng: random.Random, ann_cache: dict, train_recs: set[str]) -> list[dict]:
    eval_rows: list[dict] = []
    for dur_s in (5, 10, 20, 30):
        src = DEV_LONG_DIR / f"development_{dur_s}s.jsonl"
        rows = read_jsonl(src)
        # Deduplicate to 1 crop per recording (beat_list rows have target_frames & target_downbeat_frames)
        crops = []
        seen = set()
        for r in rows:
            if r["recording_id"] in train_recs:
                raise RuntimeError(f"recording overlap: {r['recording_id']}")
            if r["task"] == "beat_list" and r["recording_id"] not in seen:
                seen.add(r["recording_id"])
                crops.append(r)
        # Use 30 recordings at 5/10s and all 59 at 20/30s (or 30 at all for fast turnaround?
        # Wait: let's use 30 recordings at 5s/10s and 40 at 20s/30s -> 140 crops * 4 tasks?
        # Better: 30 recordings * 4 durations * 5 tasks = 600 rows! Every duration has 30 recs x 5 tasks = 150 rows.)
        rng.shuffle(crops)
        chosen_crops = crops[:30]
        for c_idx, base in enumerate(chosen_crops):
            beats, downs = _crop_events_from_row(base, ann_cache)
            dur = float(base.get("crop_duration_s", base["duration_s"]))
            for t_idx, task in enumerate(RELATIONAL_TASKS):
                edge = None
                if (c_idx + t_idx) % 7 == 0 and task in {"first_after", "next_downbeat"}:
                    edge = "late"
                elif (c_idx + t_idx) % 7 == 1 and task in {"last_before", "previous_downbeat"}:
                    edge = "early"
                t_ref = _sample_ref_time(rng, dur, force_edge=edge)
                target = _compute_relational_target(task, t_ref, beats, downs)
                is_heldout_form = ((c_idx + t_idx) % 3 == 0)
                if is_heldout_form:
                    q = HELDOUT_FORMULATIONS[task].format(t=t_ref)
                else:
                    q = TRAIN_FORMULATIONS[task][(c_idx + t_idx) % len(TRAIN_FORMULATIONS[task])].format(t=t_ref)
                row = dict(base)
                row["task"] = task
                row["task_family"] = task
                row["question"] = q
                row["target_response"] = target
                row["reference_time_s"] = t_ref
                row["held_out_formulation"] = is_heldout_form
                row["example_id"] = hashlib.sha256(
                    f"eval|{base['recording_id']}|{base['start_frame']}|{dur}|{task}|{t_ref:.2f}".encode()
                ).hexdigest()[:20]
                eval_rows.append(row)
    return eval_rows


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rng = random.Random(SEED)
    ann_cache = {}

    train_rows = build_train_250(rng, ann_cache)
    train_recs = {r["recording_id"] for r in train_rows}
    eval_rows = build_eval_relational(rng, ann_cache, train_recs)

    train_path = OUT_DIR / "train_250.jsonl"
    eval_path = OUT_DIR / "eval_relational.jsonl"
    with train_path.open("w") as f:
        for r in train_rows:
            f.write(json.dumps(r) + "\n")
    with eval_path.open("w") as f:
        for r in eval_rows:
            f.write(json.dumps(r) + "\n")

    summary = {
        "seed": SEED,
        "train_rows": len(train_rows),
        "train_unique_recordings": len(train_recs),
        "train_tasks": dict(Counter(r["task"] for r in train_rows)),
        "train_durations_s": dict(Counter(round(float(r.get("crop_duration_s", r["duration_s"]))) for r in train_rows)),
        "eval_rows": len(eval_rows),
        "eval_unique_recordings": len({r["recording_id"] for r in eval_rows}),
        "eval_tasks": dict(Counter(r["task"] for r in eval_rows)),
        "eval_durations_s": dict(Counter(round(float(r.get("crop_duration_s", r["duration_s"]))) for r in eval_rows)),
        "eval_none_targets": sum(1 for r in eval_rows if r["target_response"] == "NONE"),
        "eval_held_out_formulations": sum(1 for r in eval_rows if r["held_out_formulation"]),
        "train_dev_recording_overlap": len(train_recs & {r["recording_id"] for r in eval_rows}),
    }
    (OUT_DIR / "manifest_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
