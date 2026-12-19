#!/usr/bin/env python3
"""Build automatically generated ground-truth intermediate supervision manifests for Arms A, B, C."""
from __future__ import annotations

import json
from pathlib import Path

TRAIN_250 = Path("experiments/qc_retrieval/manifests/train_250.jsonl")
OUT_DIR = Path("experiments/structured_intermediate_supervision/manifests")
REL_TASKS = {"first_after", "last_before", "next_downbeat", "previous_downbeat", "nearest_downbeat"}


def load_crop_events(annotation_path: str, start_frame: int, duration_s: float) -> tuple[list[int], list[int]]:
    """Load crop-relative 50Hz beat and downbeat frame indices from .beats annotation file."""
    start_s = start_frame / 50.0
    end_s = start_s + duration_s
    beats, dbs = [], []
    for line in Path(annotation_path).read_text().splitlines():
        parts = line.strip().split()
        if not parts:
            continue
        t_abs = float(parts[0])
        if start_s - 1e-6 <= t_abs < end_s - 1e-6:
            t_rel = t_abs - start_s
            f = int(round(t_rel * 50.0))
            if 0 <= f < int(round(duration_s * 50.0)):
                beats.append(f)
                if len(parts) >= 2 and int(float(parts[1])) == 1:
                    dbs.append(f)
    return sorted(set(beats)), sorted(set(dbs))


def fmt_list(frames: list[int]) -> str:
    return ", ".join(f"{f / 50.0:.2f}" for f in frames) if frames else "NONE"


def fmt_one(f: int | None) -> str:
    return f"{f / 50.0:.2f}" if f is not None else "NONE"


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rows = [json.loads(l) for l in TRAIN_250.read_text().splitlines() if l.strip()]

    arm_a, arm_b, arm_c = [], [], []
    verified, mismatches = 0, 0

    for r in rows:
        task = r["task"]
        if task not in REL_TASKS:
            arm_a.append({**r, "target_interm": "", "target_answer": str(r["target_response"]).strip()})
            arm_b.append({**r, "target_interm": "", "target_answer": str(r["target_response"]).strip()})
            arm_c.append({**r, "target_interm": "", "target_answer": str(r["target_response"]).strip()})
            continue

        beats, dbs = load_crop_events(r["annotation_path"], int(r["start_frame"]), float(r["duration_s"]))
        ref_s = float(r["reference_time_s"])
        is_beat = task in {"first_after", "last_before"}
        cand = beats if is_beat else dbs
        type_lbl = "BEATS" if is_beat else "DOWNBEATS"

        prev_ev = max((f for f in cand if f / 50.0 < ref_s - 1e-6), default=None)
        next_ev = min((f for f in cand if f / 50.0 > ref_s + 1e-6), default=None)

        if task in {"first_after", "next_downbeat"}:
            filt = [f for f in cand if f / 50.0 > ref_s + 1e-6]
            filt_lbl = "AFTER_REFERENCE"
            ans_f = min(filt) if filt else None
        elif task in {"last_before", "previous_downbeat"}:
            filt = [f for f in cand if f / 50.0 < ref_s - 1e-6]
            filt_lbl = "BEFORE_REFERENCE"
            ans_f = max(filt) if filt else None
        else:  # nearest_downbeat
            filt = cand
            filt_lbl = "CANDIDATES"
            ans_f = min(cand, key=lambda f: (abs(f / 50.0 - ref_s), f)) if cand else None

        ans_str = fmt_one(ans_f)
        if ans_str == str(r["target_response"]).strip():
            verified += 1
        else:
            mismatches += 1
            # Keep original target_response for exact consistency if rounding boundary differs
            ans_str = str(r["target_response"]).strip()

        # Arm A: direct answer
        arm_a.append({
            **r,
            "train_question": r["question"],
            "target_interm": "",
            "target_answer": ans_str,
        })

        # Arm B: full structured intermediate supervision
        if task == "nearest_downbeat":
            interm_b = f"DOWNBEATS: {fmt_list(dbs)}\nPREVIOUS_DOWNBEAT: {fmt_one(prev_ev)}\nNEXT_DOWNBEAT: {fmt_one(next_ev)}\n"
            fmt_hint_b = "Respond using ONLY this exact format:\nDOWNBEATS: <comma-separated timestamps or NONE>\nPREVIOUS_DOWNBEAT: <timestamp or NONE>\nNEXT_DOWNBEAT: <timestamp or NONE>\nANSWER: <single timestamp to two decimals or NONE>"
        else:
            interm_b = f"{type_lbl}: {fmt_list(cand)}\n{filt_lbl}: {fmt_list(filt)}\n"
            fmt_hint_b = f"Respond using ONLY this exact format:\n{type_lbl}: <comma-separated timestamps or NONE>\n{filt_lbl}: <comma-separated timestamps or NONE>\nANSWER: <single timestamp to two decimals or NONE>"
        arm_b.append({
            **r,
            "train_question": f"{r['question']}\n{fmt_hint_b}",
            "target_interm": interm_b,
            "target_answer": f"ANSWER: {ans_str}",
        })

        # Arm C: compact local intermediate supervision
        prev_lbl = "PREVIOUS_BEAT" if is_beat else "PREVIOUS_DOWNBEAT"
        next_lbl = "NEXT_BEAT" if is_beat else "NEXT_DOWNBEAT"
        interm_c = f"{prev_lbl}: {fmt_one(prev_ev)}\n{next_lbl}: {fmt_one(next_ev)}\n"
        fmt_hint_c = f"Respond using ONLY this exact format:\n{prev_lbl}: <timestamp or NONE>\n{next_lbl}: <timestamp or NONE>\nANSWER: <single timestamp to two decimals or NONE>"
        arm_c.append({
            **r,
            "train_question": f"{r['question']}\n{fmt_hint_c}",
            "target_interm": interm_c,
            "target_answer": f"ANSWER: {ans_str}",
        })

    for name, data in [("A", arm_a), ("B", arm_b), ("C", arm_c)]:
        p = OUT_DIR / f"train_arm_{name}.jsonl"
        p.write_text("\n".join(json.dumps(x) for x in data) + "\n")
    print(f"Built manifests A, B, C ({len(rows)} rows each). Relational GT match: {verified}/{verified + mismatches} (mismatches={mismatches})")


if __name__ == "__main__":
    main()
