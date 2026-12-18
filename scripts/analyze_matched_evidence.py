#!/usr/bin/env python3
"""Compute aggregate metrics, contingency tables, and paired bootstrap CIs for E0-E8."""
from __future__ import annotations

from collections import Counter, defaultdict
import json
from pathlib import Path
import re

import numpy as np

OUT_DIR = Path("experiments/matched_evidence_audit")
CROP_EVENTS = OUT_DIR / "matched_crop_events.jsonl"
SUMMARY_JSON = OUT_DIR / "summary_metrics.json"

CONDITIONS = ["E0", "E1", "E2", "E3", "E4", "E5", "E6", "E7_w1", "E7_w2", "E7_w4", "E8_w1", "E8_w2", "E8_w4"]
SEED = 20261219
N_BOOT = 2000


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def parse_single_timestamp(text: str) -> tuple[bool, bool, float | None]:
    cleaned = re.sub(r"\s+", " ", str(text).strip()).rstrip(" .,:;\n")
    if cleaned.upper() == "NONE":
        return True, True, None
    m = re.search(r"(-?\d+(?:\.\d+)?)", cleaned)
    if not m:
        return False, False, None
    val = float(m.group(1))
    return (True, False, val) if np.isfinite(val) else (False, False, None)


def summarize_condition(rows: list[dict]) -> dict:
    def _stats(sub: list[dict]) -> dict:
        if not sub:
            return {"n": 0}
        num_rows = [r for r in sub if not r["is_none_target"]]
        none_rows = [r for r in sub if r["is_none_target"]]
        maes = [r["abs_error_ms"] for r in num_rows if r.get("abs_error_ms") is not None]
        inv_num = sum(1 for r in num_rows if r.get("abs_error_ms") is None)
        return {
            "n": len(sub),
            "within_50ms": float(np.mean([r["within_50ms"] for r in sub])),
            "numerical_within_50ms": float(np.mean([r["within_50ms"] for r in num_rows])) if num_rows else None,
            "numerical_n": len(num_rows),
            "none_acc": float(np.mean([r["within_50ms"] for r in none_rows])) if none_rows else None,
            "none_n": len(none_rows),
            "exact_acc": float(np.mean([r["exact_match"] for r in sub])),
            "mae_ms": float(np.mean(maes)) if maes else None,
            "invalid_non_none_count": inv_num,
            "invalid_non_none_rate": float(inv_num / len(num_rows)) if num_rows else 0.0,
            "strict_valid": float(np.mean([r["strict_valid"] for r in sub])),
        }

    out = {
        "overall": _stats(rows),
        "by_duration": {},
        "by_task": {},
        "by_formulation": {},
    }
    for d in sorted({round(r["duration_s"]) for r in rows}):
        out["by_duration"][str(d)] = _stats([r for r in rows if round(r["duration_s"]) == d])
    out["by_duration"]["20_30"] = _stats([r for r in rows if round(r["duration_s"]) in (20, 30)])
    for t in sorted({r["task"] for r in rows}):
        out["by_task"][t] = _stats([r for r in rows if r["task"] == t])
    for ho in (False, True):
        key = "held_out" if ho else "in_distribution"
        out["by_formulation"][key] = _stats([r for r in rows if bool(r.get("held_out_formulation")) == ho])

    if any(r.get("target_in_window") is not None for r in rows):
        out["by_window_coverage"] = {
            "in_window": _stats([r for r in rows if r.get("target_in_window") is True]),
            "out_of_window": _stats([r for r in rows if r.get("target_in_window") is False]),
        }
    return out


def paired_bootstrap_ci(rows_x: list[dict], rows_y: list[dict], *, n_boot: int = N_BOOT, seed: int = SEED) -> dict:
    by_rec_x = defaultdict(list)
    by_rec_y = defaultdict(list)
    for rx, ry in zip(rows_x, rows_y):
        by_rec_x[rx["recording_id"]].append(float(rx["within_50ms"]))
        by_rec_y[ry["recording_id"]].append(float(ry["within_50ms"]))
    recs = sorted(set(by_rec_x.keys()) & set(by_rec_y.keys()))
    all_x = [v for r in recs for v in by_rec_x[r]]
    all_y = [v for r in recs for v in by_rec_y[r]]
    diff_obs = float(np.mean(all_x) - np.mean(all_y))

    rng = np.random.default_rng(seed)
    n = len(recs)
    counts = np.array([len(by_rec_x[r]) for r in recs], dtype=np.float64)
    sums_x = np.array([np.sum(by_rec_x[r]) for r in recs], dtype=np.float64)
    sums_y = np.array([np.sum(by_rec_y[r]) for r in recs], dtype=np.float64)
    diffs = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        diffs[b] = (np.sum(sums_x[idx]) - np.sum(sums_y[idx])) / np.sum(counts[idx])

    return {
        "n_recs": n,
        "n_rows": len(all_x),
        "mean_x": float(np.mean(all_x)),
        "mean_y": float(np.mean(all_y)),
        "diff": diff_obs,
        "ci_low": float(np.percentile(diffs, 2.5)),
        "ci_high": float(np.percentile(diffs, 97.5)),
    }


def paired_contingency(rows_x: list[dict], rows_y: list[dict]) -> dict:
    c11 = sum(1 for x, y in zip(rows_x, rows_y) if x["within_50ms"] and y["within_50ms"])
    c10 = sum(1 for x, y in zip(rows_x, rows_y) if x["within_50ms"] and not y["within_50ms"])
    c01 = sum(1 for x, y in zip(rows_x, rows_y) if not x["within_50ms"] and y["within_50ms"])
    c00 = sum(1 for x, y in zip(rows_x, rows_y) if not x["within_50ms"] and not y["within_50ms"])
    return {"both_correct": c11, "x_only": c10, "y_only": c01, "both_wrong": c00}


def main():
    data = {c: load_jsonl(OUT_DIR / f"{c}.jsonl") for c in CONDITIONS if (OUT_DIR / f"{c}.jsonl").exists()}
    crops = {
        (c["recording_id"], round(float(c["duration_s"]), 2)): c
        for c in load_jsonl(CROP_EVENTS)
    }

    summary = {"conditions": {}, "comparisons": {}, "contingencies": {}, "per_question_audit": {}}
    for c, rows in data.items():
        summary["conditions"][c] = summarize_condition(rows)

    pairs = [
        ("E0_minus_E1", "E0", "E1"),
        ("E0_minus_E2", "E0", "E2"),
        ("E2_minus_E3", "E2", "E3"),
        ("E0_minus_E4", "E0", "E4"),
        ("E4_minus_E5", "E4", "E5"),
        ("E4_minus_E6", "E4", "E6"),
        ("E7_w1_minus_E3", "E7_w1", "E3"),
        ("E7_w2_minus_E3", "E7_w2", "E3"),
        ("E7_w4_minus_E3", "E7_w4", "E3"),
        ("E8_w1_minus_E6", "E8_w1", "E6"),
        ("E8_w2_minus_E6", "E8_w2", "E6"),
        ("E8_w4_minus_E6", "E8_w4", "E6"),
    ]
    for name, cx, cy in pairs:
        if cx in data and cy in data:
            summary["comparisons"][name] = paired_bootstrap_ci(data[cx], data[cy])
            summary["contingencies"][name] = paired_contingency(data[cx], data[cy])

    # Per-question existence & selection audit for Native (E2/E3) and O2-250 (E4/E5/E6)
    e0 = data["E0"]
    e2 = data["E2"]
    e3 = data["E3"]
    e4 = data["E4"]
    e5 = data["E5"]
    e6 = data["E6"]

    def _event_exists(row_e0: dict, events_s: list[float]) -> bool:
        _, is_none, exp_val = parse_single_timestamp(row_e0["expected_answer"])
        if is_none:
            return len(events_s) == 0 or True  # NONE is always representable; check numerical separately
        return any(abs(t - exp_val) <= 0.050 + 1e-6 for t in events_s)

    nat_exists_num, o2_exists_num = [], []
    e6_correct_when_o2_list_misses = 0
    o2_list_misses_num = 0
    for i in range(len(e0)):
        r0 = e0[i]
        c = crops[(r0["recording_id"], round(float(r0["duration_s"]), 2))]
        is_db = "downbeat" in r0["task"]
        nat_evs = c["native_downbeats_s"] if is_db else c["native_beats_s"]
        o2_evs = c["o2_downbeats_s"] if is_db else c["o2_beats_s"]
        if not r0["is_none_target"]:
            ne = _event_exists(r0, nat_evs)
            oe = _event_exists(r0, o2_evs)
            nat_exists_num.append(ne)
            o2_exists_num.append(oe)
            if not oe:
                o2_list_misses_num += 1
                if e6[i]["within_50ms"]:
                    e6_correct_when_o2_list_misses += 1

    summary["per_question_audit"] = {
        "numerical_n": len(nat_exists_num),
        "native_list_contains_target_50ms": float(np.mean(nat_exists_num)),
        "native_det_selected_when_present": float(np.mean([
            e2[i]["within_50ms"] for i, r0 in enumerate(e0)
            if not r0["is_none_target"] and _event_exists(r0, crops[(r0["recording_id"], round(float(r0["duration_s"]), 2))]["native_downbeats_s" if "downbeat" in r0["task"] else "native_beats_s"])
        ])),
        "native_qwen_selected_when_present": float(np.mean([
            e3[i]["within_50ms"] for i, r0 in enumerate(e0)
            if not r0["is_none_target"] and _event_exists(r0, crops[(r0["recording_id"], round(float(r0["duration_s"]), 2))]["native_downbeats_s" if "downbeat" in r0["task"] else "native_beats_s"])
        ])),
        "o2_list_contains_target_50ms": float(np.mean(o2_exists_num)),
        "o2_det_selected_when_present": float(np.mean([
            e4[i]["within_50ms"] for i, r0 in enumerate(e0)
            if not r0["is_none_target"] and _event_exists(r0, crops[(r0["recording_id"], round(float(r0["duration_s"]), 2))]["o2_downbeats_s" if "downbeat" in r0["task"] else "o2_beats_s"])
        ])),
        "o2_qwen_selected_when_present": float(np.mean([
            e5[i]["within_50ms"] for i, r0 in enumerate(e0)
            if not r0["is_none_target"] and _event_exists(r0, crops[(r0["recording_id"], round(float(r0["duration_s"]), 2))]["o2_downbeats_s" if "downbeat" in r0["task"] else "o2_beats_s"])
        ])),
        "o2_list_misses_target_count": o2_list_misses_num,
        "e6_correct_despite_o2_list_missing_count": e6_correct_when_o2_list_misses,
        "e6_correct_despite_o2_list_missing_rate": float(e6_correct_when_o2_list_misses / o2_list_misses_num) if o2_list_misses_num else 0.0,
    }

    SUMMARY_JSON.write_text(json.dumps(summary, indent=2))
    print(f"Wrote {SUMMARY_JSON}")


if __name__ == "__main__":
    main()
