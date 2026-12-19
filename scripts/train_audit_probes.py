#!/usr/bin/env python3
"""Train P1 (linear), P2 (2-layer MLP), and P3 (local temporal CNN) probes on extracted representations."""
from __future__ import annotations

import csv
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn

OUT_DIR = Path("experiments/representation_comprehension_audit")
CACHE_DIR = OUT_DIR / "cache"
OUT_CSV = OUT_DIR / "probe_results.csv"

REPS = [
    "R0_T", "R0_G", "R0_S", "R0_All",
    "R1_T", "R1_G", "R1_S",
    "R2", "R3_L0", "R3_L1", "R4",
    "R5", "R6", "R7", "R8", "R9",
    "ts_R5", "ts_R6", "ts_R7", "ts_R8", "ts_R9",
]


def build_targets(meta: list[dict]) -> dict[str, np.ndarray]:
    """Build aligned 50 Hz frame-level and crop-level targets from annotations."""
    beat_y, db_y, joint_y = [], [], []
    local_bpm, beat_phase, db_phase = [], [], []
    prev_b, next_b, prev_d, next_d = [], [], [], []
    global_bpm, meter_bpb = [], []
    crop_slices = []
    cursor = 0

    for m in meta:
        n = int(m["frame_count"])
        crop_slices.append((cursor, cursor + n))
        cursor += n
        bf = sorted(int(x) for x in m["target_frames"])
        df = sorted(int(x) for x in m["target_downbeat_frames"])
        b_arr = np.array(bf, dtype=np.float32) / 50.0
        d_arr = np.array(df, dtype=np.float32) / 50.0
        t_arr = np.arange(n, dtype=np.float32) / 50.0

        # Binary targets with +-1 frame (+-20ms) target window for clean training
        by = np.zeros(n, dtype=np.float32)
        dy = np.zeros(n, dtype=np.float32)
        jy = np.zeros(n, dtype=np.int64)
        for f in bf:
            lo, hi = max(0, f - 1), min(n, f + 2)
            by[lo:hi] = 1.0
            jy[lo:hi] = 1
        for f in df:
            lo, hi = max(0, f - 1), min(n, f + 2)
            dy[lo:hi] = 1.0
            jy[lo:hi] = 2

        beat_y.append(by)
        db_y.append(dy)
        joint_y.append(jy)

        # Distances & phases
        pb = np.full(n, 1.0, dtype=np.float32)
        nb = np.full(n, 1.0, dtype=np.float32)
        pd = np.full(n, 2.0, dtype=np.float32)
        nd = np.full(n, 2.0, dtype=np.float32)
        bp = np.zeros(n, dtype=np.float32)
        dp = np.zeros(n, dtype=np.float32)
        lb = np.full(n, 120.0, dtype=np.float32)

        if len(b_arr) >= 2:
            ibis = np.diff(b_arr)
            gbpm = float(np.clip(60.0 / np.median(ibis), 40.0, 240.0))
        else:
            gbpm = 120.0
        global_bpm.append(gbpm)

        # Meter (beats per complete bar)
        if len(df) >= 2:
            counts = [sum(1 for b in bf if df[i] <= b < df[i + 1]) for i in range(len(df) - 1)]
            counts = [c for c in counts if 1 <= c <= 12]
            bpb = int(np.bincount(counts).argmax()) if counts else 0
        else:
            bpb = 0
        meter_bpb.append(bpb)

        if len(b_arr) > 0:
            idx_r = np.searchsorted(b_arr, t_arr, side="right")
            has_l = idx_r > 0
            has_r = idx_r < len(b_arr)
            pb[has_l] = np.clip(t_arr[has_l] - b_arr[idx_r[has_l] - 1], 0.0, 2.0)
            nb[has_r] = np.clip(b_arr[idx_r[has_r]] - t_arr[has_r], 0.0, 2.0)
            both = has_l & has_r
            if np.any(both):
                span = np.maximum(b_arr[idx_r[both]] - b_arr[idx_r[both] - 1], 0.1)
                bp[both] = pb[both] / span
                lb[both] = np.clip(60.0 / span, 40.0, 240.0)
        if len(d_arr) > 0:
            idx_d = np.searchsorted(d_arr, t_arr, side="right")
            has_dl = idx_d > 0
            has_dr = idx_d < len(d_arr)
            pd[has_dl] = np.clip(t_arr[has_dl] - d_arr[idx_d[has_dl] - 1], 0.0, 4.0)
            nd[has_dr] = np.clip(d_arr[idx_d[has_dr]] - t_arr[has_dr], 0.0, 4.0)
            both_d = has_dl & has_dr
            if np.any(both_d):
                span_d = np.maximum(d_arr[idx_d[both_d]] - d_arr[idx_d[both_d] - 1], 0.2)
                dp[both_d] = pd[both_d] / span_d

        local_bpm.append(lb)
        beat_phase.append(bp)
        db_phase.append(dp)
        prev_b.append(pb)
        next_b.append(nb)
        prev_d.append(pd)
        next_d.append(nd)

    return {
        "beat_detection": np.concatenate(beat_y),
        "downbeat_detection": np.concatenate(db_y),
        "joint_tracking": np.concatenate(joint_y),
        "local_tempo": np.concatenate(local_bpm),
        "beat_phase": np.concatenate(beat_phase),
        "downbeat_phase": np.concatenate(db_phase),
        "prev_beat": np.concatenate(prev_b),
        "next_beat": np.concatenate(next_b),
        "prev_downbeat": np.concatenate(prev_d),
        "next_downbeat": np.concatenate(next_d),
        "global_tempo": np.array(global_bpm, dtype=np.float32),
        "meter_bpb": np.array(meter_bpb, dtype=np.int64),
        "crop_slices": np.array(crop_slices, dtype=np.int64),
    }


def fit_pca(x_tr: np.ndarray, k: int = 64) -> tuple[np.ndarray, np.ndarray]:
    mean = x_tr.mean(axis=0, keepdims=True)
    xc = x_tr - mean
    # Fast randomized-like SVD on subsample if huge
    if xc.shape[0] > 4000:
        rng = np.random.default_rng(20261219)
        xs = xc[rng.choice(xc.shape[0], 4000, replace=False)]
    else:
        xs = xc
    _, _, vt = np.linalg.svd(xs, full_matrices=False)
    proj = vt[:k].T
    return mean.astype(np.float32), proj.astype(np.float32)


def make_model(family: str, in_dim: int, out_dim: int, is_seq: bool = False) -> nn.Module:
    if family == "P1":
        return nn.Linear(in_dim, out_dim)
    if family == "P2":
        return nn.Sequential(nn.Linear(in_dim, 64), nn.GELU(), nn.Linear(64, out_dim))
    if family == "P3":
        if is_seq:
            return nn.Linear(in_dim, out_dim)
        return nn.Sequential(
            nn.Conv1d(in_dim, 64, kernel_size=5, padding=2),
            nn.GELU(),
            nn.Conv1d(64, out_dim, kernel_size=1),
        )
    raise ValueError(family)


def train_eval_probe(
    family: str,
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    x_dv: np.ndarray,
    y_dv: np.ndarray,
    task_type: str,
    device: torch.device,
    epochs: int = 35,
    lr: float = 3e-3,
    is_seq: bool = False,
) -> tuple[float, int]:
    torch.manual_seed(20261219)
    in_dim = x_tr.shape[-1]
    out_dim = 1 if task_type in {"bce", "reg"} else int(max(y_tr.max(), y_dv.max()) + 1)
    model = make_model(family, in_dim, out_dim, is_seq=is_seq).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)

    if family == "P3" and not is_seq:
        xt = torch.tensor(x_tr, dtype=torch.float32, device=device).T.unsqueeze(0)
        xd = torch.tensor(x_dv, dtype=torch.float32, device=device).T.unsqueeze(0)
    else:
        xt = torch.tensor(x_tr, dtype=torch.float32, device=device)
        xd = torch.tensor(x_dv, dtype=torch.float32, device=device)

    yt = torch.tensor(y_tr, dtype=torch.long if task_type == "ce" else torch.float32, device=device)

    for _ in range(epochs):
        opt.zero_grad(set_to_none=True)
        out = model(xt)
        if family == "P3" and not is_seq:
            out = out[0].T
        if task_type == "bce":
            pos_w = torch.tensor([min(10.0, float((yt == 0).sum()) / max(1.0, float((yt == 1).sum())))], device=device)
            loss = nn.functional.binary_cross_entropy_with_logits(out.squeeze(-1), yt, pos_weight=pos_w)
        elif task_type == "ce":
            loss = nn.functional.cross_entropy(out, yt)
        else:
            loss = nn.functional.mse_loss(out.squeeze(-1), yt)
        loss.backward()
        opt.step()

    with torch.inference_mode():
        pred = model(xd)
        if family == "P3" and not is_seq:
            pred = pred[0].T
        if task_type == "bce":
            p = (torch.sigmoid(pred.squeeze(-1)) >= 0.5).float().cpu().numpy()
            tp = float(np.sum((p == 1) & (y_dv == 1)))
            fp = float(np.sum((p == 1) & (y_dv == 0)))
            fn = float(np.sum((p == 0) & (y_dv == 1)))
            score = (2 * tp) / max(1.0, 2 * tp + fp + fn)
        elif task_type == "ce":
            p = pred.argmax(dim=-1).cpu().numpy()
            score = float(np.mean(p == y_dv))
        else:
            p = pred.squeeze(-1).cpu().numpy()
            ss_res = float(np.sum((y_dv - p) ** 2))
            ss_tot = float(np.sum((y_dv - np.mean(y_dv)) ** 2)) + 1e-8
            score = float(1.0 - ss_res / ss_tot)
    return score, n_params


def main():
    t0 = time.perf_counter()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    tr_npz = np.load(CACHE_DIR / "train_reps.npz")
    dv_npz = np.load(CACHE_DIR / "dev_reps.npz")
    tr_meta = json.loads((CACHE_DIR / "train_meta.json").read_text())
    dv_meta = json.loads((CACHE_DIR / "dev_meta.json").read_text())

    tr_y = build_targets(tr_meta)
    dv_y = build_targets(dv_meta)

    frame_tasks = [
        ("beat_detection", "bce"),
        ("downbeat_detection", "bce"),
        ("joint_tracking", "ce"),
        ("local_tempo", "reg"),
        ("beat_phase", "reg"),
        ("downbeat_phase", "reg"),
        ("prev_beat", "reg"),
        ("next_beat", "reg"),
        ("prev_downbeat", "reg"),
        ("next_downbeat", "reg"),
    ]
    seq_tasks = [
        ("global_tempo", "reg"),
        ("meter_bpb", "ce"),
    ]

    # Build control features (random, timestamp_only, temporal_shuffled of R4)
    rng = np.random.default_rng(20261219)
    n_tr, n_dv = tr_y["beat_detection"].shape[0], dv_y["beat_detection"].shape[0]
    controls = {
        "ctrl_random": (rng.standard_normal((n_tr, 64)).astype(np.float32), rng.standard_normal((n_dv, 64)).astype(np.float32)),
        "ctrl_temporal_shuffled_R4": (
            tr_npz["R4"].astype(np.float32)[rng.permutation(n_tr)],
            dv_npz["R4"].astype(np.float32)[rng.permutation(n_dv)],
        ),
    }

    all_rows = []
    rep_sources = [(k, tr_npz[k].astype(np.float32), dv_npz[k].astype(np.float32)) for k in REPS]
    rep_sources += [(k, v[0], v[1]) for k, v in controls.items()]

    for rep_name, x_tr_raw, x_dv_raw in rep_sources:
        # Standardize using train stats
        mu = x_tr_raw.mean(axis=0, keepdims=True)
        sd = x_tr_raw.std(axis=0, keepdims=True) + 1e-6
        x_tr_std = (x_tr_raw - mu) / sd
        x_dv_std = (x_dv_raw - mu) / sd

        # PCA-64 controlled representation (train-only fitted)
        if x_tr_std.shape[-1] > 64:
            p_mu, proj = fit_pca(x_tr_std, k=64)
            x_tr_pca = (x_tr_std - p_mu) @ proj
            x_dv_pca = (x_dv_std - p_mu) @ proj
        else:
            x_tr_pca, x_dv_pca = x_tr_std, x_dv_std

        for family in ["P1", "P2", "P3"]:
            for dim_mode, xtr, xdv in [("pca64", x_tr_pca, x_dv_pca)] + ([("native", x_tr_std, x_dv_std)] if family == "P1" else []):
                for t_name, t_type in frame_tasks:
                    score, n_params = train_eval_probe(family, xtr, tr_y[t_name], xdv, dv_y[t_name], t_type, device)
                    all_rows.append({
                        "representation": rep_name, "family": family, "dim_mode": dim_mode,
                        "task": t_name, "metric": "f1" if t_type == "bce" else ("acc" if t_type == "ce" else "r2"),
                        "score": round(score, 4), "params": n_params,
                    })
                # Sequence-level tasks (mean-pooled per crop)
                if family == "P1":
                    xtr_s = np.stack([xtr[lo:hi].mean(axis=0) for lo, hi in tr_y["crop_slices"]], axis=0)
                    xdv_s = np.stack([xdv[lo:hi].mean(axis=0) for lo, hi in dv_y["crop_slices"]], axis=0)
                    for t_name, t_type in seq_tasks:
                        score, n_params = train_eval_probe(family, xtr_s, tr_y[t_name], xdv_s, dv_y[t_name], t_type, device, epochs=60, is_seq=True)
                        all_rows.append({
                            "representation": rep_name, "family": family, "dim_mode": dim_mode,
                            "task": t_name, "metric": "acc" if t_type == "ce" else "r2",
                            "score": round(score, 4), "params": n_params,
                        })
        print(f"Probed {rep_name}", flush=True)

    with OUT_CSV.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["representation", "family", "dim_mode", "task", "metric", "score", "params"])
        writer.writeheader()
        writer.writerows(all_rows)
    print(f"Saved {len(all_rows)} probe rows to {OUT_CSV} in {time.perf_counter()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
