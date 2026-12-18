#!/usr/bin/env python3
"""Analyze Matched Evidence & Reasoning Audit (E0-E8) and write summary_metrics.json."""
from __future__ import annotations

from collections import defaultdict
import json
from pathlib import Path

import numpy as np

AUDIT_DIR = Path("experiments/matched_evidence_audit")
REL_MANIFEST = Path("experiments/qc_retrieval/manifests/eval_relational.jsonl")
CROP_EVENTS = AUDIT_DIR / "matched_crop_events.jsonl"
OUT_JSON = AUDIT_DIR / "summary_metrics.json"
OUT_PER_Q = AUDIT_DIR / "per_question_audit.jsonl"

SEED = 20261218
N_BOOT = 10000

CONDITIONS = [
    "E0", "E1", "E2", "E3", "E4", "E5", "E6",
    "E7_w1", "E7_w2", "E7_w4",
    "E8_w1", "E8_w2", "E8_w4",
]


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def paired_bootstrap_ci(
    rows_x: list[dict],
    rows_y: list[dict],
    value_fn,
    *,
    n_boot: int = N_BOOT,
    seed: int = SEED,
) -> dict:
    """Recording-clustered paired bootstrap for mean(x) - mean(y)."""
    by_rec_x = defaultdict(list)
    by_rec_y = defaultdict(list)
    for rx, ry in zip(rows_x, rows_y):
        vx = value_fn(rx)
        vy = value_fn(ry)
        if vx is None or vy is None:
            continue
        by_rec_x[rx["recording_id"]].append(float(vx))
        by_rec_y[ry["recording_id"]].append(float(vy))
    recs = sorted(set(by_rec_x.keys()) & set(by_rec_y.keys()))
    if not recs:
        return {"n_recs": 0, "n_rows": 0, "mean_x": None, "mean_y": None, "diff": None, "ci_low": None, "ci_high": None}

    all_x = [v for r in recs for v in by_rec_x[r]]
    all_y = [v for r in recs for v in by_rec_y[r]]
    diff_obs = float(np.mean(all_x) - np.mean(all_y))

    rng = np.random.default_rng(seed)
    n = len(recs)
    diffs = np.empty(n_boot, dtype=np.float64)
    counts = np.array([len(by_rec_x[r]) for r in recs], dtype=np.float64)
    sums_x = np.array([np.sum(by_rec_x[r]) for r in recs], dtype=np.float64)
    sums_y = np.array([np.sum(by_rec_y[r]) for r in recs], dtype=np.float64)
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        tot = np.sum(counts[idx])
        diffs[b] = (np.sum(sums_x[idx]) - np.sum(sums_y[idx])) / tot

    return {
        "n_recs": n,
        "n_rows": len(all_x),
        "mean_x": float(np.mean(all_x)),
        "mean_y": float(np.mean(all_y)),
        "diff": diff_obs,
        "ci_low": float(np.percentile(diffs, 2.5)),
        "ci_high": float(np.percentile(diffs, 97.5)),
    }


def _group_stats(sub: list[dict]) -> dict:
    if not sub:
        return {"n": 0}
    maes = [r["abs_error_ms"] for r in sub if r.get("abs_error_ms") is not None]
    non_none = [r for r in sub if not r.get("is_none_target")]
    none_rows = [r for r in sub if r.get("is_none_target")]
    invalid_overall = sum(1 for r in sub if not r.get("strict_valid", True))
    invalid_non_none = sum(1 for r in non_none if r.get("abs_error_ms") is None)
    return {
        "n": len(sub),
        "within_50ms": float(np.mean([r["within_50ms"] for r in sub])),
        "numerical_within_50ms": float(np.mean([r["within_50ms"] for r in non_none])) if non_none else None,
        "numerical_n": len(non_none),
        "none_acc": float(np.mean([r["exact_match"] for r in none_rows])) if none_rows else None,
        "none_n": len(none_rows),
        "exact_acc": float(np.mean([r["exact_match"] for r in sub])),
        "mae_ms": float(np.mean(maes)) if maes else None,
        "invalid_count": invalid_overall,
        "invalid_rate": float(invalid_overall / len(sub)),
        "invalid_non_none_count": invalid_non_none,
        "invalid_non_none_rate": float(invalid_non_none / len(non_none)) if non_none else 0.0,
        "strict_valid_rate": float(np.mean([r.get("strict_valid", True) for r in sub])),
    }


def summarize_condition(rows: list[dict]) -> dict:
    out = {"overall": _group_stats(rows)}
    out["by_task"] = {}
    for task in ["first_after", "last_before", "next_downbeat", "previous_downbeat", "nearest_downbeat"]:
        out["by_task"][task] = _group_stats([r for r in rows if r["task"] == task])
    out["by_duration"] = {}
    for dur in [5.0, 10.0, 20.0, 30.0]:
        out["by_duration"][f"{int(dur)}s"] = _group_stats([r for r in rows if abs(float(r["duration_s"]) - dur) < 0.1])
    out["by_duration"]["20_30s"] = _group_stats([r for r in rows if float(r["duration_s"]) >= 19.9])
    out["by_held_out"] = {
        "held_out_true": _group_stats([r for r in rows if r.get("held_out_formulation")]),
        "held_out_false": _group_stats([r for r in rows if not r.get("held_out_formulation")]),
    }
    if any(r.get("target_in_window") is not None for r in rows):
        in_win = [r for r in rows if r.get("target_in_window") is True]
        out_win = [r for r in rows if r.get("target_in_window") is False]
        out["by_window_containment"] = {
            "in_window": _group_stats(in_win),
            "out_of_window": {
                **_group_stats(out_win),
                "pred_none_count": sum(1 for r in out_win if str(r.get("response", "")).strip().upper() == "NONE"),
                "pred_none_rate": float(
                    np.mean([str(r.get("response", "")).strip().upper() == "NONE" for r in out_win])
                ) if out_win else None,
            },
        }
    return out


def contingency_2x2(a_flags: list[bool], b_flags: list[bool]) -> dict:
    tt = sum(1 for a, b in zip(a_flags, b_flags) if a and b)
    tf = sum(1 for a, b in zip(a_flags, b_flags) if a and not b)
    ft = sum(1 for a, b in zip(a_flags, b_flags) if not a and b)
    ff = sum(1 for a, b in zip(a_flags, b_flags) if not a and not b)
    return {"TT": tt, "TF": tf, "FT": ft, "FF": ff, "n": len(a_flags)}


def main():
    rel_rows = load_jsonl(REL_MANIFEST)
    crop_map = {
        (c["recording_id"], int(c["start_frame"]), round(float(c["duration_s"]), 2)): c
        for c in load_jsonl(CROP_EVENTS)
    }

    cond_rows: dict[str, list[dict]] = {}
    for cond in CONDITIONS:
        p = AUDIT_DIR / f"{cond}.jsonl"
        if not p.exists():
            raise FileNotFoundError(f"Missing condition file: {p}")
        rows = load_jsonl(p)
        assert len(rows) == len(rel_rows), f"{cond} has {len(rows)} rows, expected {len(rel_rows)}"
        cond_rows[cond] = rows

    summaries = {cond: summarize_condition(rows) for cond, rows in cond_rows.items()}

    # Per-question event existence & audit table
    per_q = []
    for i, r in enumerate(rel_rows):
        key = (r["recording_id"], int(r["start_frame"]), round(float(r["duration_s"]), 2))
        ev = crop_map[key]
        is_none = str(r["target_response"]).strip().upper() == "NONE"
        is_beat_task = r["task"] in {"first_after", "last_before"}
        nat_list = ev["native_beats_s"] if is_beat_task else ev["native_downbeats_s"]
        o2_list = ev["o2_beats_s"] if is_beat_task else ev["o2_downbeats_s"]

        if is_none:
            nat_exists = None
            o2_exists = None
        else:
            exp_val = float(r["target_response"])
            nat_exists = any(abs(t - exp_val) <= 0.050 + 1e-6 for t in nat_list)
            o2_exists = any(abs(t - exp_val) <= 0.050 + 1e-6 for t in o2_list)

        rec = {
            "index": i,
            "recording_id": r["recording_id"],
            "corpus": r["corpus"],
            "duration_s": float(r["duration_s"]),
            "task": r["task"],
            "held_out_formulation": bool(r["held_out_formulation"]),
            "reference_time_s": float(r["reference_time_s"]),
            "target_response": r["target_response"],
            "is_none_target": is_none,
            "native_event_exists_50ms": nat_exists,
            "o2_event_exists_50ms": o2_exists,
        }
        for cond in CONDITIONS:
            rec[f"{cond}_w50"] = bool(cond_rows[cond][i]["within_50ms"])
            rec[f"{cond}_exact"] = bool(cond_rows[cond][i]["exact_match"])
            rec[f"{cond}_response"] = cond_rows[cond][i]["response"]
        per_q.append(rec)

    with OUT_PER_Q.open("w") as f:
        for rec in per_q:
            f.write(json.dumps(rec) + "\n")

    # Paired contingency tables
    num_q = [q for q in per_q if not q["is_none_target"]]
    none_q = [q for q in per_q if q["is_none_target"]]

    contingencies = {
        "all_600": {
            "E0_vs_E1": contingency_2x2([q["E0_w50"] for q in per_q], [q["E1_w50"] for q in per_q]),
            "E2_vs_E3": contingency_2x2([q["E2_w50"] for q in per_q], [q["E3_w50"] for q in per_q]),
            "E4_vs_E5": contingency_2x2([q["E4_w50"] for q in per_q], [q["E5_w50"] for q in per_q]),
            "E4_vs_E6": contingency_2x2([q["E4_w50"] for q in per_q], [q["E6_w50"] for q in per_q]),
            "E5_vs_E6": contingency_2x2([q["E5_w50"] for q in per_q], [q["E6_w50"] for q in per_q]),
            "E3_vs_E7_w2": contingency_2x2([q["E3_w50"] for q in per_q], [q["E7_w2_w50"] for q in per_q]),
            "E6_vs_E8_w2": contingency_2x2([q["E6_w50"] for q in per_q], [q["E8_w2_w50"] for q in per_q]),
        },
        "numerical_514": {
            "native_exists_vs_E2_det": contingency_2x2([q["native_event_exists_50ms"] for q in num_q], [q["E2_w50"] for q in num_q]),
            "native_exists_vs_E3_qwen": contingency_2x2([q["native_event_exists_50ms"] for q in num_q], [q["E3_w50"] for q in num_q]),
            "native_exists_vs_E6_direct": contingency_2x2([q["native_event_exists_50ms"] for q in num_q], [q["E6_w50"] for q in num_q]),
            "o2_exists_vs_E4_det": contingency_2x2([q["o2_event_exists_50ms"] for q in num_q], [q["E4_w50"] for q in num_q]),
            "o2_exists_vs_E5_qwen": contingency_2x2([q["o2_event_exists_50ms"] for q in num_q], [q["E5_w50"] for q in num_q]),
            "o2_exists_vs_E6_direct": contingency_2x2([q["o2_event_exists_50ms"] for q in num_q], [q["E6_w50"] for q in num_q]),
        },
        "none_86": {
            "E2_vs_E3": contingency_2x2([q["E2_w50"] for q in none_q], [q["E3_w50"] for q in none_q]),
            "E4_vs_E5": contingency_2x2([q["E4_w50"] for q in none_q], [q["E5_w50"] for q in none_q]),
            "E4_vs_E6": contingency_2x2([q["E4_w50"] for q in none_q], [q["E6_w50"] for q in none_q]),
        },
    }

    # Paired bootstrap comparisons
    comparisons_spec = [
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
        ("E1_minus_E3", "E1", "E3"),
        ("E1_minus_E5", "E1", "E5"),
        ("E3_minus_E5", "E3", "E5"),
        ("E2_minus_E4", "E2", "E4"),
        ("E7_w2_minus_E8_w2", "E7_w2", "E8_w2"),
    ]

    bootstrap = {}
    for label, cx, cy in comparisons_spec:
        rx, ry = cond_rows[cx], cond_rows[cy]
        bootstrap[label] = {
            "overall_w50": paired_bootstrap_ci(rx, ry, lambda r: float(r["within_50ms"])),
            "numerical_w50": paired_bootstrap_ci(rx, ry, lambda r: None if r.get("is_none_target") else float(r["within_50ms"])),
            "none_acc": paired_bootstrap_ci(rx, ry, lambda r: float(r["exact_match"]) if r.get("is_none_target") else None),
            "exact_acc": paired_bootstrap_ci(rx, ry, lambda r: float(r["exact_match"])),
            "dur_20_30s_w50": paired_bootstrap_ci(rx, ry, lambda r: float(r["within_50ms"]) if float(r["duration_s"]) >= 19.9 else None),
            "held_out_w50": paired_bootstrap_ci(rx, ry, lambda r: float(r["within_50ms"]) if r.get("held_out_formulation") else None),
        }

    out = {
        "conditions": summaries,
        "contingencies": contingencies,
        "paired_bootstrap": bootstrap,
    }
    OUT_JSON.write_text(json.dumps(out, indent=2))
    print(f"Wrote {OUT_JSON} and {OUT_PER_Q}")

    print("\n=== SUMMARY (within_50ms / num_w50 / none_acc / exact / mae_ms) ===")
    for cond in CONDITIONS:
        s = summaries[cond]["overall"]
        mae_str = f"{s['mae_ms']:.1f}" if s["mae_ms"] is not None else "N/A"
        print(
            f"{cond:6s}: w50={s['within_50ms']:.4f} | num={s['numerical_within_50ms']:.4f} | "
            f"none={s['none_acc']:.4f} | exact={s['exact_acc']:.4f} | mae={mae_str}ms | "
            f"inv_non_none={s['invalid_non_none_count']}"
        )


if __name__ == "__main__":
    main()
