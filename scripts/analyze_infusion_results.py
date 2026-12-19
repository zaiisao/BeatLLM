#!/usr/bin/env python3
"""Aggregate all Phase I & Phase II metrics, paired bootstrap CIs, causal controls, and efficiency."""
from __future__ import annotations

from collections import defaultdict
import json
from pathlib import Path

import numpy as np

BASE_DIR = Path("experiments/timestamp_latent_infusion")
EVAL_DIR = BASE_DIR / "eval"
RUNS_DIR = BASE_DIR / "runs"
OUT_JSON = BASE_DIR / "summary_metrics.json"

SEED = 20261218
N_BOOT = 10000
ARMS = ["A", "B", "C", "D", "E"]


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


def summarize_relational(rows: list[dict]) -> dict:
    if not rows:
        return {}
    def _stats(sub: list[dict]) -> dict:
        if not sub:
            return {"n": 0}
        non_none = [r for r in sub if not r.get("is_none_target")]
        none_rows = [r for r in sub if r.get("is_none_target")]
        maes = [r["abs_error_ms"] for r in non_none if r.get("abs_error_ms") is not None]
        inv_non_none = sum(1 for r in non_none if r.get("abs_error_ms") is None)
        prefills = [r["prefill_s"] for r in sub if r.get("prefill_s") is not None]
        gens = [r["gen_s"] for r in sub if r.get("gen_s") is not None]
        return {
            "n": len(sub),
            "within_50ms": float(np.mean([r["within_50ms"] for r in sub])),
            "numerical_w50": float(np.mean([r["within_50ms"] for r in non_none])) if non_none else None,
            "none_acc": float(np.mean([r["exact_match"] for r in none_rows])) if none_rows else None,
            "exact_acc": float(np.mean([r["exact_match"] for r in sub])),
            "mae_ms": float(np.mean(maes)) if maes else None,
            "invalid_non_none": inv_non_none,
            "strict_valid": float(np.mean([r["strict_valid"] for r in sub])),
            "mean_input_tokens": float(np.mean([r["input_tokens"] for r in sub])),
            "mean_prefill_ms": float(np.mean(prefills) * 1000.0) if prefills else None,
            "mean_gen_ms": float(np.mean(gens) * 1000.0) if gens else None,
            "mean_e2e_ms": float(np.mean([r["latency_s"] for r in sub]) * 1000.0),
        }
    out = {"overall": _stats(rows), "by_duration": {}, "by_held_out": {}}
    for dur in [5, 10, 20, 30]:
        out["by_duration"][f"{dur}s"] = _stats([r for r in rows if abs(float(r["duration_s"]) - dur) < 0.1])
    out["by_duration"]["20_30s"] = _stats([r for r in rows if float(r["duration_s"]) >= 19.9])
    out["by_held_out"]["true"] = _stats([r for r in rows if r.get("held_out_formulation")])
    out["by_held_out"]["false"] = _stats([r for r in rows if not r.get("held_out_formulation")])
    return out


def summarize_dev_panel(rows: list[dict]) -> dict:
    if not rows:
        return {}
    beat_rows = [r for r in rows if r["task"] in {"beat_list", "joint_list"} and "beat" in r.get("scores", {})]
    db_rows = [r for r in rows if r["task"] in {"downbeat_list", "joint_list"} and "downbeat" in r.get("scores", {})]
    joint_rows = [r for r in rows if r["task"] == "joint_list"]
    tempo_rows = [r for r in rows if r["task"] == "overall_tempo"]
    bpb_rows = [r for r in rows if r["task"] == "beats_per_complete_bar"]
    return {
        "n": len(rows),
        "beat_f20": float(np.mean([r["scores"]["beat"]["20"]["f1"] for r in beat_rows])) if beat_rows else None,
        "beat_f50": float(np.mean([r["scores"]["beat"]["50"]["f1"] for r in beat_rows])) if beat_rows else None,
        "beat_f70": float(np.mean([r["scores"]["beat"]["70"]["f1"] for r in beat_rows])) if beat_rows else None,
        "downbeat_f20": float(np.mean([r["scores"]["downbeat"]["20"]["f1"] for r in db_rows])) if db_rows else None,
        "downbeat_f50": float(np.mean([r["scores"]["downbeat"]["50"]["f1"] for r in db_rows])) if db_rows else None,
        "downbeat_f70": float(np.mean([r["scores"]["downbeat"]["70"]["f1"] for r in db_rows])) if db_rows else None,
        "joint_beat_f50": float(np.mean([r["scores"]["beat"]["50"]["f1"] for r in joint_rows])) if joint_rows else None,
        "joint_db_f50": float(np.mean([r["scores"]["downbeat"]["50"]["f1"] for r in joint_rows])) if joint_rows else None,
        "tempo_within_4pct": float(np.mean([r.get("tempo_within_4pct", False) for r in tempo_rows])) if tempo_rows else None,
        "bpb_first_num": float(np.mean([r.get("first_num_match", False) for r in bpb_rows])) if bpb_rows else None,
        "strict_valid": float(np.mean([r.get("strict_valid", False) for r in rows])),
        "mean_input_tokens": float(np.mean([r["input_tokens"] for r in rows])),
        "mean_e2e_ms": float(np.mean([r["latency_s"] for r in rows]) * 1000.0),
    }


def main():
    rel_by_arm = {arm: load_jsonl(EVAL_DIR / f"arm_{arm}_relational.jsonl") for arm in ARMS}
    dev5_by_arm = {arm: load_jsonl(EVAL_DIR / f"arm_{arm}_dev_5s.jsonl") or load_jsonl(EVAL_DIR / f"arm_{arm}_dev5s.jsonl") for arm in ARMS}
    dev10_by_arm = {arm: load_jsonl(EVAL_DIR / f"arm_{arm}_dev_10s.jsonl") or load_jsonl(EVAL_DIR / f"arm_{arm}_dev10s.jsonl") for arm in ARMS}

    train_summaries = {}
    for arm in ARMS:
        s_path = RUNS_DIR / f"arm_{arm}" / "train_summary_250.json"
        log_path = RUNS_DIR / f"arm_{arm}" / "train_log.jsonl"
        tsum = json.loads(s_path.read_text()) if s_path.exists() else {}
        logs = load_jsonl(log_path)
        if logs:
            tsum["mean_grad_norm"] = float(np.mean([x["grad_norm"] for x in logs]))
            tsum["mean_output_proj_grad_norm"] = float(np.mean([x["output_proj_grad_norm"] for x in logs]))
            tsum["mean_residual_to_ts_rms_ratio"] = float(np.mean([x["residual_to_ts_rms_ratio"] for x in logs]))
        train_summaries[arm] = tsum

    rel_summaries = {arm: summarize_relational(rows) for arm, rows in rel_by_arm.items()}
    dev5_summaries = {arm: summarize_dev_panel(rows) for arm, rows in dev5_by_arm.items()}
    dev10_summaries = {arm: summarize_dev_panel(rows) for arm, rows in dev10_by_arm.items()}

    # Paired bootstrap comparisons on relational (all 600) and dev_5s/dev_10s beat_f50
    bootstrap = {}
    for label, ax, ay in [
        ("B_vs_A", "B", "A"),
        ("C_vs_A", "C", "A"),
        ("C_vs_B", "C", "B"),
        ("C_vs_D", "C", "D"),
        ("C_vs_E", "C", "E"),
        ("D_vs_A", "D", "A"),
        ("E_vs_A", "E", "A"),
    ]:
        bootstrap[label] = {
            "rel_w50": paired_bootstrap_ci(rel_by_arm[ax], rel_by_arm[ay], lambda r: float(r["within_50ms"])),
            "rel_num_w50": paired_bootstrap_ci(rel_by_arm[ax], rel_by_arm[ay], lambda r: None if r.get("is_none_target") else float(r["within_50ms"])),
        }
        if dev5_by_arm[ax] and dev5_by_arm[ay]:
            bootstrap[label]["dev5_beat_f50"] = paired_bootstrap_ci(
                dev5_by_arm[ax], dev5_by_arm[ay],
                lambda r: float(r["scores"]["beat"]["50"]["f1"]) if r["task"] in {"beat_list", "joint_list"} and "beat" in r.get("scores", {}) else None,
            )
            bootstrap[label]["dev5_db_f50"] = paired_bootstrap_ci(
                dev5_by_arm[ax], dev5_by_arm[ay],
                lambda r: float(r["scores"]["downbeat"]["50"]["f1"]) if r["task"] in {"downbeat_list", "joint_list"} and "downbeat" in r.get("scores", {}) else None,
            )

    # Causal controls on Arm C (first 150 rows of relational)
    causal = {}
    c_actual_150 = rel_by_arm["C"][:150]
    if c_actual_150:
        causal["actual"] = summarize_relational(c_actual_150)["overall"]
    for ctrl in ["zero_infusion", "donor", "shuffled", "no_timestamp", "wrong_positions"]:
        c_rows = load_jsonl(EVAL_DIR / f"arm_C_relational_{ctrl}.jsonl")
        if c_rows:
            causal[ctrl] = summarize_relational(c_rows)["overall"]

    out = {
        "training": train_summaries,
        "relational": rel_summaries,
        "dev_5s": dev5_summaries,
        "dev_10s": dev10_summaries,
        "paired_bootstrap": bootstrap,
        "causal_controls_arm_C_150": causal,
    }
    OUT_JSON.write_text(json.dumps(out, indent=2))
    print(f"Wrote {OUT_JSON}")


if __name__ == "__main__":
    main()
