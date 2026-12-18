#!/usr/bin/env python3
"""Aggregate metrics and recording-clustered paired bootstrap CIs for QC retrieval."""
from __future__ import annotations

from collections import Counter, defaultdict
import json
from pathlib import Path

import numpy as np

EVAL_DIR = Path("experiments/qc_retrieval/eval")
RUNS_DIR = Path("experiments/qc_retrieval/runs")
MANIFEST_SUMMARY = Path("experiments/qc_retrieval/manifests/manifest_summary.json")
OUT_JSON = Path("experiments/qc_retrieval/summary_metrics.json")

SEED = 20261218
N_BOOT = 2000


def load_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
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
        return {"n_recs": 0, "mean_x": None, "mean_y": None, "diff": None, "ci_low": None, "ci_high": None}

    x_means = np.array([np.mean(by_rec_x[r]) for r in recs])
    y_means = np.array([np.mean(by_rec_y[r]) for r in recs])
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


def summarize_relational(rows: list[dict]) -> dict:
    if not rows:
        return {}
    def _group_stats(sub: list[dict]) -> dict:
        if not sub:
            return {"n": 0}
        maes = [r["abs_error_ms"] for r in sub if r.get("abs_error_ms") is not None]
        non_none = [r for r in sub if not r.get("is_none_target")]
        invalid_non_none = sum(1 for r in non_none if r.get("abs_error_ms") is None)
        none_rows = [r for r in sub if r.get("is_none_target")]
        return {
            "n": len(sub),
            "exact_acc": float(np.mean([r["exact_match"] for r in sub])),
            "within_50ms": float(np.mean([r["within_50ms"] for r in sub])),
            "mae_ms": float(np.mean(maes)) if maes else None,
            "invalid_non_none_count": invalid_non_none,
            "invalid_non_none_rate": float(invalid_non_none / len(non_none)) if non_none else 0.0,
            "none_acc": float(np.mean([r["exact_match"] for r in none_rows])) if none_rows else None,
            "none_n": len(none_rows),
            "strict_valid": float(np.mean([r["strict_valid"] for r in sub])),
            "eos_rate": float(np.mean([r["eos"] for r in sub])),
            "mean_latency_s": float(np.mean([r["latency_s"] for r in sub])),
            "mean_input_tokens": float(np.mean([r["input_tokens"] for r in sub])),
        }

    out = {"overall": _group_stats(rows), "by_duration": {}, "by_task": {}, "by_formulation": {}}
    for d in sorted({round(r["duration_s"]) for r in rows}):
        out["by_duration"][str(d)] = _group_stats([r for r in rows if round(r["duration_s"]) == d])
    out["by_duration"]["20_30"] = _group_stats([r for r in rows if round(r["duration_s"]) in (20, 30)])
    for t in sorted({r["task"] for r in rows}):
        out["by_task"][t] = _group_stats([r for r in rows if r["task"] == t])
    for ho in (False, True):
        key = "held_out" if ho else "in_distribution"
        out["by_formulation"][key] = _group_stats([r for r in rows if bool(r.get("held_out_formulation")) == ho])
    return out


def summarize_dev_panel(rows: list[dict]) -> dict:
    if not rows:
        return {}
    out = {
        "n": len(rows),
        "strict_valid": float(np.mean([r["strict_valid"] for r in rows])),
        "eos_rate": float(np.mean([r["eos"] for r in rows])),
        "mean_latency_s": float(np.mean([r["latency_s"] for r in rows])),
        "mean_input_tokens": float(np.mean([r["input_tokens"] for r in rows])),
        "by_task": {},
    }
    for task in ("beat_list", "downbeat_list", "joint_list"):
        sub = [r for r in rows if r["task"] == task]
        if not sub:
            continue
        entry = {
            "n": len(sub),
            "strict_valid": float(np.mean([r["strict_valid"] for r in sub])),
            "eos_rate": float(np.mean([r["eos"] for r in sub])),
        }
        for ev in ("beat", "downbeat"):
            ev_rows = [r for r in sub if ev in r.get("scores", {})]
            if not ev_rows:
                continue
            ev_stats = {}
            for ms in ("20", "50", "70"):
                ev_stats[ms] = {
                    m: float(np.mean([r["scores"][ev][ms][m] for r in ev_rows]))
                    for m in ("f1", "precision", "recall")
                }
            errs = [
                np.mean(r["scores"][ev]["50"]["timing_errors_frames"]) * 20.0
                for r in ev_rows if r["scores"][ev]["50"]["timing_errors_frames"]
            ]
            ev_stats["mae_ms"] = float(np.mean(errs)) if errs else None
            ev_stats["mean_abs_count_err"] = float(np.mean([
                abs(r.get(f"{ev}_count_error", 0)) for r in ev_rows
            ]))
            ev_stats["mean_missing"] = float(np.mean([
                r["scores"][ev]["50"]["n_reference"] - r["scores"][ev]["50"]["matches"] for r in ev_rows
            ]))
            ev_stats["mean_additional"] = float(np.mean([
                r["scores"][ev]["50"]["n_predicted"] - r["scores"][ev]["50"]["matches"] for r in ev_rows
            ]))
            entry[ev] = ev_stats
        out["by_task"][task] = entry

    bpb = [r for r in rows if r["task"] == "beats_per_complete_bar"]
    if bpb:
        out["by_task"]["beats_per_complete_bar"] = {
            "n": len(bpb),
            "exact_acc": float(np.mean([r["exact_match"] for r in bpb])),
            "first_num_acc": float(np.mean([bool(r.get("first_num_match")) for r in bpb])),
            "strict_valid": float(np.mean([r["strict_valid"] for r in bpb])),
        }
    tempo = [r for r in rows if r["task"] == "overall_tempo"]
    if tempo:
        errs = [r["tempo_abs_error"] for r in tempo if r.get("tempo_abs_error") is not None]
        out["by_task"]["overall_tempo"] = {
            "n": len(tempo),
            "exact_acc": float(np.mean([r["exact_match"] for r in tempo])),
            "within_4pct_acc": float(np.mean([bool(r.get("tempo_within_4pct")) for r in tempo])),
            "mae_bpm": float(np.mean(errs)) if errs else None,
            "strict_valid": float(np.mean([r["strict_valid"] for r in tempo])),
        }
    return out


def main():
    summary = {"training": {}, "relational": {}, "dev_panels": {}, "bootstrap": {}, "causal_controls": {}}

    for arm in ("A", "B", "C", "D"):
        p = RUNS_DIR / f"arm_{arm}" / "training_summary.json"
        if p.exists():
            summary["training"][arm] = json.loads(p.read_text())

    rel_files = {
        "O2_250": EVAL_DIR / "o2_250_relational.jsonl",
        "A": EVAL_DIR / "arm_A_relational.jsonl",
        "B": EVAL_DIR / "arm_B_relational.jsonl",
        "C": EVAL_DIR / "arm_C_relational.jsonl",
        "D": EVAL_DIR / "arm_D_relational.jsonl",
    }
    rel_data = {k: load_jsonl(p) for k, p in rel_files.items() if p.exists()}
    for k, rows in rel_data.items():
        summary["relational"][k] = summarize_relational(rows)

    for panel in ("dev5s", "dev10s", "dev20s", "dev30s"):
        summary["dev_panels"][panel] = {}
        for arm, prefix in [("O2_250", "o2_250"), ("A", "arm_A"), ("B", "arm_B"), ("C", "arm_C"), ("D", "arm_D")]:
            p = EVAL_DIR / f"{prefix}_{panel}.jsonl"
            if p.exists():
                summary["dev_panels"][panel][arm] = summarize_dev_panel(load_jsonl(p))

    # Paired bootstraps for C vs B, C vs A, C vs D, A vs O2_250
    if "C" in rel_data:
        for other in ("B", "A", "D", "O2_250"):
            if other not in rel_data:
                continue
            summary["bootstrap"][f"C_vs_{other}_rel_overall_w50"] = paired_bootstrap_ci(
                rel_data["C"], rel_data[other], lambda r: r["within_50ms"]
            )
            c_2030 = [r for r in rel_data["C"] if round(r["duration_s"]) in (20, 30)]
            o_2030 = [r for r in rel_data[other] if round(r["duration_s"]) in (20, 30)]
            summary["bootstrap"][f"C_vs_{other}_rel_20_30_w50"] = paired_bootstrap_ci(
                c_2030, o_2030, lambda r: r["within_50ms"]
            )

    if "A" in rel_data and "O2_250" in rel_data:
        a_2030 = [r for r in rel_data["A"] if round(r["duration_s"]) in (20, 30)]
        o_2030 = [r for r in rel_data["O2_250"] if round(r["duration_s"]) in (20, 30)]
        summary["bootstrap"]["A_vs_O2_250_rel_20_30_w50"] = paired_bootstrap_ci(
            a_2030, o_2030, lambda r: r["within_50ms"]
        )

    # Event F1 bootstrap on dev30s for C vs B and C vs A
    dev30 = {
        arm: load_jsonl(EVAL_DIR / f"arm_{arm}_dev30s.jsonl")
        for arm in ("A", "B", "C") if (EVAL_DIR / f"arm_{arm}_dev30s.jsonl").exists()
    }
    if "C" in dev30 and "B" in dev30:
        for task, ev in [("beat_list", "beat"), ("downbeat_list", "downbeat"), ("joint_list", "beat"), ("joint_list", "downbeat")]:
            c_sub = [r for r in dev30["C"] if r["task"] == task]
            b_sub = [r for r in dev30["B"] if r["task"] == task]
            summary["bootstrap"][f"C_vs_B_dev30s_{task}_{ev}_f50"] = paired_bootstrap_ci(
                c_sub, b_sub, lambda r, e=ev: r["scores"][e]["50"]["f1"]
            )
    if "C" in dev30 and "A" in dev30:
        for task, ev in [("beat_list", "beat"), ("downbeat_list", "downbeat"), ("joint_list", "beat"), ("joint_list", "downbeat")]:
            c_sub = [r for r in dev30["C"] if r["task"] == task]
            a_sub = [r for r in dev30["A"] if r["task"] == task]
            summary["bootstrap"][f"C_vs_A_dev30s_{task}_{ev}_f50"] = paired_bootstrap_ci(
                c_sub, a_sub, lambda r, e=ev: r["scores"][e]["50"]["f1"]
            )

    # Causal controls
    if "C" in rel_data:
        act = rel_data["C"]
        for ctrl in ("wrong_question", "null_question", "donor", "zero_audio"):
            cp = EVAL_DIR / f"arm_C_relational_{ctrl}.jsonl"
            if cp.exists():
                crows = load_jsonl(cp)
                st = summarize_relational(crows)
                st["identical_to_actual_rate"] = float(np.mean([a["response"] == c["response"] for a, c in zip(act, crows)]))
                summary["causal_controls"][ctrl] = st

    OUT_JSON.write_text(json.dumps(summary, indent=2))
    print(f"Wrote {OUT_JSON}")


if __name__ == "__main__":
    main()
