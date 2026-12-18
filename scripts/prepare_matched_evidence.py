#!/usr/bin/env python3
"""Prepare matched crop-level event lists and evaluate deterministic conditions E0, E2, E4, E6."""
from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, "/disk3/jaehoon/BeatLLM-migration/checkout/external/explore-this")
from explore_this.model.subgrid import BeatSubgrid  # noqa: E402

from beatllm.evaluation.parsing import parse_joint_events
from beatllm.tasks import BeatEvent, format_joint, quantize_time


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]

REL_MANIFEST = Path("experiments/qc_retrieval/manifests/eval_relational.jsonl")
O2_REL_EVAL = Path("experiments/qc_retrieval/eval/o2_250_relational.jsonl")
EVAL_DIR = Path("experiments/qc_retrieval/eval")
OUT_DIR = Path("experiments/matched_evidence_audit")


def deterministic_retrieve(
    task: str,
    t_ref: float,
    beat_times_s: list[float],
    downbeat_times_s: list[float],
) -> str:
    ref_q = quantize_time(t_ref, 50.0) / 50.0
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


def format_joint_from_times(beats_s: list[float], downbeats_s: list[float]) -> str:
    db_frames = {quantize_time(t, 50.0) for t in downbeats_s}
    all_frames = sorted({quantize_time(t, 50.0) for t in beats_s} | db_frames)
    events = [BeatEvent(f, f in db_frames) for f in all_frames]
    return format_joint(events, frame_rate_hz=50.0, decimals=2, empty="NONE")


def score_prediction(pred_str: str, expected_str: str) -> dict:
    exp = expected_str.strip()
    pred = pred_str.strip()
    exp_none = (exp.upper() == "NONE")
    pred_none = (pred.upper() == "NONE")
    if exp_none:
        return {
            "expected_answer": exp,
            "response": pred,
            "exact_match": pred_none,
            "within_50ms": pred_none,
            "abs_error_ms": None,
            "is_none_target": True,
            "strict_valid": pred_none,
        }
    try:
        exp_val = float(exp)
    except ValueError:
        exp_val = None
    try:
        pred_val = None if pred_none else float(pred)
    except ValueError:
        pred_val = None

    exact = (pred == exp) or (pred_val is not None and exp_val is not None and abs(pred_val - exp_val) < 1e-6)
    w50 = (pred_val is not None and exp_val is not None and abs(pred_val - exp_val) <= 0.050 + 1e-6)
    mae = (abs(pred_val - exp_val) * 1000.0) if (pred_val is not None and exp_val is not None) else None
    return {
        "expected_answer": exp,
        "response": pred,
        "exact_match": bool(exact),
        "within_50ms": bool(w50),
        "abs_error_ms": mae,
        "is_none_target": False,
        "strict_valid": pred_val is not None or pred_none,
    }


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rel_rows = read_jsonl(REL_MANIFEST)

    # Load O2-250 generated joint_list predictions for 5/10/20/30s
    o2_joint = {}
    for dur in (5, 10, 20, 30):
        for r in read_jsonl(EVAL_DIR / f"o2_250_dev{dur}s.jsonl"):
            if r["task"] == "joint_list":
                o2_joint[(r["recording_id"], round(float(r["duration_s"]), 2))] = r

    # Official Explore This native Viterbi decoder
    viterbi_decoder = BeatSubgrid(
        max_beat_meter=4, max_downbeat_meter=7,
        mask_method="viterbi", viterbi_transition_prob=0.1,
    )

    # Extract matched events once per unique crop (120 crops)
    crop_events = {}
    for r in rel_rows:
        key = (r["recording_id"], int(r["start_frame"]), round(float(r["duration_s"]), 2))
        if key in crop_events:
            continue
        dur_s = float(r["duration_s"])
        # 1. Ground truth
        gt_frames = [int(x) for x in r["target_frames"]]
        gt_db_frames = set(int(x) for x in r["target_downbeat_frames"])
        gt_beats = [f / 50.0 for f in gt_frames]
        gt_dbs = [f / 50.0 for f in gt_frames if f in gt_db_frames]
        gt_text = format_joint_from_times(gt_beats, gt_dbs)

        # 2. Explore This native Viterbi decoded events
        with np.load(r["feature_cache"], allow_pickle=False) as archive:
            subgrid_vals = torch.as_tensor(np.array(archive["subgrid__values"], copy=True))
            times = torch.as_tensor(np.array(archive["subgrid__times_s"], copy=True))
            if times.ndim == 2:
                times = times[0]
            valid = (
                torch.as_tensor(np.array(archive["subgrid__valid"], copy=True)).bool()[0]
                if "subgrid__valid" in archive.files
                else torch.ones_like(times, dtype=torch.bool)
            )
        idx = torch.where(valid)[0]
        sel_times = times[idx]
        post = subgrid_vals[0, idx, :280].float()
        post = post / post.sum(-1, keepdim=True).clamp_min(1e-12)
        logits = post.clamp_min(1e-30).log()[None]
        mask = torch.ones((1, len(idx)), dtype=torch.bool)
        with torch.inference_mode():
            b_mask, db_mask = viterbi_decoder.calculate_masks(logits, mask)
        nat_beats = sorted(float(x) for x in sel_times[b_mask[0]].tolist())
        nat_dbs = sorted(float(x) for x in sel_times[db_mask[0]].tolist())
        nat_text = format_joint_from_times(nat_beats, nat_dbs)

        # 3. O2-250 generated joint_list
        o2_row = o2_joint[(r["recording_id"], round(dur_s, 2))]
        parsed = parse_joint_events(o2_row["response"], duration_s=dur_s, frame_rate_hz=50.0, eos=o2_row["eos"])
        o2_beats = sorted(f / 50.0 for f in parsed.recoverable_beats)
        o2_dbs = sorted(f / 50.0 for f in parsed.recoverable_downbeats)
        o2_text = o2_row["response"]

        crop_events[key] = {
            "recording_id": r["recording_id"],
            "corpus": r["corpus"],
            "start_frame": int(r["start_frame"]),
            "duration_s": dur_s,
            "feature_cache": r["feature_cache"],
            "gt_beats_s": gt_beats,
            "gt_downbeats_s": gt_dbs,
            "gt_joint_text": gt_text,
            "native_beats_s": nat_beats,
            "native_downbeats_s": nat_dbs,
            "native_joint_text": nat_text,
            "o2_beats_s": o2_beats,
            "o2_downbeats_s": o2_dbs,
            "o2_joint_text": o2_text,
            "o2_joint_eos": bool(o2_row["eos"]),
            "o2_joint_strict_valid": bool(parsed.strict_valid),
        }

    with (OUT_DIR / "matched_crop_events.jsonl").open("w") as f:
        for ev in crop_events.values():
            f.write(json.dumps(ev) + "\n")
    print(f"Saved {len(crop_events)} unique crop event records.")

    # Evaluate E0, E2, E4 and copy E6
    e0_rows, e2_rows, e4_rows = [], [], []
    e0_mismatches = 0
    for r in rel_rows:
        key = (r["recording_id"], int(r["start_frame"]), round(float(r["duration_s"]), 2))
        ev = crop_events[key]
        base_meta = {
            "recording_id": r["recording_id"],
            "corpus": r["corpus"],
            "duration_s": float(r["duration_s"]),
            "task": r["task"],
            "held_out_formulation": bool(r["held_out_formulation"]),
            "reference_time_s": float(r["reference_time_s"]),
            "question": r["question"],
        }

        p0 = deterministic_retrieve(r["task"], r["reference_time_s"], ev["gt_beats_s"], ev["gt_downbeats_s"])
        s0 = score_prediction(p0, r["target_response"])
        if not s0["exact_match"]:
            e0_mismatches += 1
        e0_rows.append({"condition": "E0", **base_meta, **s0})

        p2 = deterministic_retrieve(r["task"], r["reference_time_s"], ev["native_beats_s"], ev["native_downbeats_s"])
        s2 = score_prediction(p2, r["target_response"])
        e2_rows.append({"condition": "E2", **base_meta, **s2})

        p4 = deterministic_retrieve(r["task"], r["reference_time_s"], ev["o2_beats_s"], ev["o2_downbeats_s"])
        s4 = score_prediction(p4, r["target_response"])
        e4_rows.append({"condition": "E4", **base_meta, **s4})

    print(f"E0 exact_match: {len(e0_rows) - e0_mismatches}/{len(e0_rows)} (mismatches={e0_mismatches})")
    if e0_mismatches != 0:
        raise RuntimeError(f"E0 failed to reproduce manifest targets ({e0_mismatches} mismatches)")

    for name, rows in [("E0", e0_rows), ("E2", e2_rows), ("E4", e4_rows)]:
        with (OUT_DIR / f"{name}.jsonl").open("w") as f:
            for row in rows:
                f.write(json.dumps(row) + "\n")
        print(f"{name}: within_50ms={np.mean([x['within_50ms'] for x in rows]):.4f}, exact={np.mean([x['exact_match'] for x in rows]):.4f}")

    # Copy E6 from o2_250_relational.jsonl
    e6_rows = read_jsonl(O2_REL_EVAL)
    assert len(e6_rows) == 600
    with (OUT_DIR / "E6.jsonl").open("w") as f:
        for row in e6_rows:
            row_copy = dict(row)
            row_copy["condition"] = "E6"
            f.write(json.dumps(row_copy) + "\n")
    print(f"E6: within_50ms={np.mean([x['within_50ms'] for x in e6_rows]):.4f}, exact={np.mean([x['exact_match'] for x in e6_rows]):.4f}")


if __name__ == "__main__":
    main()
