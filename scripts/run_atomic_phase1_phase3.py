#!/usr/bin/env python3
"""Phase I (Atomic Operations A-E) and Phase III (Numerical Representation Controls) on frozen Qwen3.5-9B."""
from __future__ import annotations

import json
from pathlib import Path
import random
import re
import time

import numpy as np
import torch

from beatllm.backbones.qwen import generate as qwen_generate, load_qwen

QWEN_PATH = (
    "/disk3/hf_cache/mir_llm_embedding_poc_v2/hub/models--Qwen--Qwen3.5-9B/"
    "snapshots/c202236235762e1c871ad0ccb60c8ee5ba337b9a"
)
PANEL_PATH = Path("experiments/constrained_event_selection_audit/gt/panel.jsonl")
OUT_DIR = Path("experiments/atomic_temporal_reasoning_audit")


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text().splitlines() if l.strip()]


def parse_events(event_text: str) -> tuple[list[int], list[int]]:
    """Return (beat_frames, downbeat_frames) sorted at 50Hz. Downbeats count as beats."""
    beats, dbs = [], []
    for line in event_text.strip().splitlines():
        line = line.strip()
        if not line or line.upper() == "NONE":
            continue
        parts = line.split(":")
        t_s = float(parts[0].strip())
        lbl = parts[1].strip().upper()
        f = int(round(t_s * 50.0))
        beats.append(f)
        if lbl == "DB":
            dbs.append(f)
    return sorted(set(beats)), sorted(set(dbs))


def fmt_val(f: int, mode: str) -> str:
    if mode == "sec":
        return f"{f / 50.0:.2f}"
    if mode == "ms":
        return str(f * 20)
    if mode == "frame":
        return str(f)
    raise ValueError(mode)


def parse_num_list(text: str) -> list[float] | None:
    cleaned = text.strip().rstrip(".")
    if cleaned.upper() == "NONE":
        return []
    nums = re.findall(r"-?\d+(?:\.\d+)?", cleaned)
    if not nums:
        return None
    return [float(x) for x in nums]


def parse_single_num(text: str) -> tuple[bool, bool, float | None]:
    cleaned = text.strip().rstrip(" .,:;\n")
    if cleaned.upper() == "NONE":
        return True, True, None
    m = re.match(r"^(-?\d+(?:\.\d+)?)$", cleaned)
    if m:
        return True, False, float(m.group(1))
    m2 = re.search(r"(-?\d+(?:\.\d+)?)", cleaned)
    if m2:
        return False, False, float(m2.group(1))
    return False, False, None


def list_prf(pred: list[float] | None, gold: list[float], tol: float = 1e-4) -> dict:
    if pred is None:
        return {"exact": False, "precision": 0.0, "recall": 0.0, "f1": 0.0, "valid": False}
    if not gold and not pred:
        return {"exact": True, "precision": 1.0, "recall": 1.0, "f1": 1.0, "valid": True}
    if not gold or not pred:
        return {"exact": False, "precision": 0.0, "recall": 0.0, "f1": 0.0, "valid": True}
    p_matched = [False] * len(pred)
    g_matched = [False] * len(gold)
    for gi, gv in enumerate(gold):
        for pi, pv in enumerate(pred):
            if not p_matched[pi] and abs(pv - gv) <= tol:
                p_matched[pi] = True
                g_matched[gi] = True
                break
    tp = sum(g_matched)
    prec = tp / len(pred) if pred else 0.0
    rec = tp / len(gold) if gold else 0.0
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    exact = (len(pred) == len(gold)) and all(abs(a - b) <= tol for a, b in zip(pred, gold))
    return {"exact": exact, "precision": prec, "recall": rec, "f1": f1, "valid": True}


def ask_qwen(backbone, prompt: str, max_new_tokens: int = 128) -> dict:
    device = backbone.embedding_layer.weight.device
    ids = backbone.chat_ids([{"role": "user", "content": prompt}], enable_thinking=False, add_generation_prompt=True).unsqueeze(0).to(device)
    embeds = backbone.embedding_layer(ids)
    attn = torch.ones_like(ids, dtype=torch.long)
    t0 = time.perf_counter()
    with torch.inference_mode():
        gen = qwen_generate(backbone, embeds, attention_mask=attn, max_new_tokens=max_new_tokens, do_sample=False)
    gen["latency_s"] = time.perf_counter() - t0
    return gen


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    panel = read_jsonl(PANEL_PATH)

    # First verify R5 deterministic oracle on all 600 rows
    r5_ok = 0
    gt_intermediates = []
    for r in panel:
        beats, dbs = parse_events(r["event_text"])
        task = r["task"]
        ref_s = float(r["reference_time_s"])
        ref_f_exact = round(ref_s * 50.0)
        is_exact_frame = abs(ref_f_exact / 50.0 - ref_s) < 1e-6
        type_list = beats if task in {"first_after", "last_before"} else dbs
        if task in {"first_after", "next_downbeat"}:
            temp_list = [f for f in type_list if f / 50.0 > ref_s + 1e-6]
            ans = f"{min(temp_list)/50.0:.2f}" if temp_list else "NONE"
        elif task in {"last_before", "previous_downbeat"}:
            temp_list = [f for f in type_list if f / 50.0 < ref_s - 1e-6]
            ans = f"{max(temp_list)/50.0:.2f}" if temp_list else "NONE"
        else:  # nearest_downbeat
            temp_list = list(type_list)
            ans = f"{min(temp_list, key=lambda f: (abs(f/50.0 - ref_s), f))/50.0:.2f}" if temp_list else "NONE"
        if ans == r["expected_answer"]:
            r5_ok += 1
        gt_intermediates.append({
            "index": r["index"],
            "recording_id": r["recording_id"],
            "duration_s": r["duration_s"],
            "task": task,
            "reference_time_s": ref_s,
            "ref_exact_50hz": is_exact_frame,
            "gt_beats_f": beats,
            "gt_downbeats_f": dbs,
            "gt_type_list_f": type_list,
            "gt_temp_list_f": temp_list,
            "expected_answer": r["expected_answer"],
            "r5_oracle_match": (ans == r["expected_answer"]),
        })
    (OUT_DIR / "gt_intermediates.jsonl").write_text("\n".join(json.dumps(x) for x in gt_intermediates) + "\n")
    print(f"R5 deterministic oracle: {r5_ok}/{len(panel)}", flush=True)
    assert r5_ok == len(panel), f"R5 mismatch: {r5_ok}/{len(panel)}"

    # Load frozen Qwen3.5-9B
    backbone = load_qwen(
        QWEN_PATH, revision="c202236235762e1c871ad0ccb60c8ee5ba337b9a",
        dtype="bfloat16", device_map="cuda:0", local_files_only=True,
    )
    backbone.freeze()

    # Use a deterministic stratified sample of 150 rows for atomic ops (30 per task) to run cleanly & fast
    rng = random.Random(20261219)
    by_task = {}
    for g in gt_intermediates:
        by_task.setdefault(g["task"], []).append(g)
    sample = []
    for t in sorted(by_task.keys()):
        grp = list(by_task[t])
        rng.shuffle(grp)
        sample.extend(grp[:30])

    results = {}

    # A. Event-type filtering (beat & downbeat)
    print("Phase I-A: Event-type filtering...", flush=True)
    a_beat, a_db = [], []
    panel_by_idx = {r["index"]: r for r in panel}
    for g in sample[:60]:
        ev_text = panel_by_idx[g["index"]]["event_text"]
        # Beat filter (downbeats count as beats)
        p_b = f"Events (timestamp: B for beat, DB for downbeat; downbeats also count as beats):\n{ev_text}\n\nReturn all beat timestamps as a comma-separated list to two decimals, or NONE. Output only the list."
        gen_b = ask_qwen(backbone, p_b, max_new_tokens=256)
        pred_b = parse_num_list(gen_b["text"])
        gold_b = [f / 50.0 for f in g["gt_beats_f"]]
        a_beat.append(list_prf(pred_b, gold_b))
        # Downbeat filter
        p_d = f"Events (timestamp: B for beat, DB for downbeat):\n{ev_text}\n\nReturn all downbeat (DB) timestamps as a comma-separated list to two decimals, or NONE. Output only the list."
        gen_d = ask_qwen(backbone, p_d, max_new_tokens=160)
        pred_d = parse_num_list(gen_d["text"])
        gold_d = [f / 50.0 for f in g["gt_downbeats_f"]]
        a_db.append(list_prf(pred_d, gold_d))
    results["phase1_A_event_filter"] = {
        "beat_exact": float(np.mean([x["exact"] for x in a_beat])),
        "beat_f1": float(np.mean([x["f1"] for x in a_beat])),
        "beat_prec": float(np.mean([x["precision"] for x in a_beat])),
        "beat_rec": float(np.mean([x["recall"] for x in a_beat])),
        "db_exact": float(np.mean([x["exact"] for x in a_db])),
        "db_f1": float(np.mean([x["f1"] for x in a_db])),
        "db_prec": float(np.mean([x["precision"] for x in a_db])),
        "db_rec": float(np.mean([x["recall"] for x in a_db])),
        "n": len(a_beat),
    }
    print("  I-A:", results["phase1_A_event_filter"], flush=True)

    # B. Temporal comparison & filtering (across sec, ms, frame -> Phase III too!)
    print("Phase I-B & III: Temporal comparison (sec / ms / frame)...", flush=True)
    b_stats = {}
    for mode in ["sec", "ms", "frame"]:
        scores = []
        for g in sample:
            if g["task"] == "nearest_downbeat" or not g["ref_exact_50hz"]:
                continue
            ref_f = round(g["reference_time_s"] * 50.0)
            cand_str = ", ".join(fmt_val(f, mode) for f in g["gt_type_list_f"]) if g["gt_type_list_f"] else "NONE"
            ref_str = fmt_val(ref_f, mode)
            if g["task"] in {"first_after", "next_downbeat"}:
                op = "strictly greater than"
            else:
                op = "strictly less than"
            p = f"Values: {cand_str}\nReference: {ref_str}\nReturn all values {op} the reference as a comma-separated list, or NONE. Output only the list."
            gen = ask_qwen(backbone, p, max_new_tokens=200)
            pred = parse_num_list(gen["text"])
            gold = [float(fmt_val(f, mode)) for f in g["gt_temp_list_f"]]
            tol = 1e-4 if mode == "sec" else 0.1
            scores.append(list_prf(pred, gold, tol=tol))
        b_stats[mode] = {
            "exact": float(np.mean([x["exact"] for x in scores])),
            "f1": float(np.mean([x["f1"] for x in scores])),
            "prec": float(np.mean([x["precision"] for x in scores])),
            "rec": float(np.mean([x["recall"] for x in scores])),
            "n": len(scores),
        }
        print(f"  I-B [{mode:5s}]: exact={b_stats[mode]['exact']:.3f} f1={b_stats[mode]['f1']:.3f} n={b_stats[mode]['n']}", flush=True)
    results["phase1_B_temporal_filter_and_phase3"] = b_stats

    # C. Extremum selection (chronological vs shuffled, across sec / ms / frame)
    print("Phase I-C & III: Extremum selection (chrono & shuffled, sec / ms / frame)...", flush=True)
    c_stats = {}
    for mode in ["sec", "ms", "frame"]:
        for order_kind in ["chrono", "shuffled"]:
            ok_list = []
            for g in sample:
                if g["task"] == "nearest_downbeat" or not g["gt_temp_list_f"]:
                    continue
                vals = list(g["gt_temp_list_f"])
                if order_kind == "shuffled":
                    rng.shuffle(vals)
                cand_str = ", ".join(fmt_val(f, mode) for f in vals)
                want_min = g["task"] in {"first_after", "next_downbeat"}
                word = "smallest (earliest)" if want_min else "largest (latest)"
                gold_f = min(vals) if want_min else max(vals)
                gold_v = float(fmt_val(gold_f, mode))
                p = f"Values: {cand_str}\nReturn the single {word} value. Output only the number."
                gen = ask_qwen(backbone, p, max_new_tokens=32)
                _, _, pv = parse_single_num(gen["text"])
                tol = 1e-4 if mode == "sec" else 0.1
                ok_list.append(float(pv is not None and abs(pv - gold_v) <= tol))
            key = f"{mode}_{order_kind}"
            c_stats[key] = {"acc": float(np.mean(ok_list)), "n": len(ok_list)}
            print(f"  I-C [{key:15s}]: acc={c_stats[key]['acc']:.3f} n={c_stats[key]['n']}", flush=True)
    results["phase1_C_extremum_and_phase3"] = c_stats

    # D. Nearest-event selection (across sec / ms / frame)
    print("Phase I-D & III: Nearest-event selection (sec / ms / frame)...", flush=True)
    d_stats = {}
    nd_rows = [g for g in by_task["nearest_downbeat"] if g["gt_type_list_f"] and g["ref_exact_50hz"]][:30]
    for mode in ["sec", "ms", "frame"]:
        ok_list = []
        for g in nd_rows:
            ref_f = round(g["reference_time_s"] * 50.0)
            cand_str = ", ".join(fmt_val(f, mode) for f in g["gt_type_list_f"])
            ref_str = fmt_val(ref_f, mode)
            gold_f = min(g["gt_type_list_f"], key=lambda f: (abs(f - ref_f), f))
            gold_v = float(fmt_val(gold_f, mode))
            p = f"Values: {cand_str}\nReference: {ref_str}\nReturn the single value closest to the reference (break ties by choosing the smaller value). Output only the number."
            gen = ask_qwen(backbone, p, max_new_tokens=32)
            _, _, pv = parse_single_num(gen["text"])
            tol = 1e-4 if mode == "sec" else 0.1
            ok_list.append(float(pv is not None and abs(pv - gold_v) <= tol))
        d_stats[mode] = {"acc": float(np.mean(ok_list)), "n": len(ok_list)}
        print(f"  I-D [{mode:5s}]: acc={d_stats[mode]['acc']:.3f} n={d_stats[mode]['n']}", flush=True)
    results["phase1_D_nearest_and_phase3"] = d_stats

    # E. Empty-set recognition
    print("Phase I-E: Empty-set recognition...", flush=True)
    e_empty_explicit = []
    for _ in range(20):
        gen = ask_qwen(backbone, "Candidates: NONE\nReturn the earliest value, or NONE if no candidates exist. Output only the value or NONE.", max_new_tokens=16)
        e_empty_explicit.append(float(gen["text"].strip().upper() == "NONE"))
    e_no_temp = []
    for g in [x for x in gt_intermediates if x["expected_answer"] == "NONE" and x["gt_type_list_f"]][:30]:
        cand_str = ", ".join(f"{f/50.0:.2f}" for f in g["gt_type_list_f"])
        op = "strictly greater than" if g["task"] in {"first_after", "next_downbeat"} else "strictly less than"
        p = f"Values: {cand_str}\nReference: {g['reference_time_s']:.2f}\nReturn all values {op} the reference, or NONE if none exist. Output only the list or NONE."
        gen = ask_qwen(backbone, p, max_new_tokens=32)
        e_no_temp.append(float(gen["text"].strip().upper() == "NONE"))
    e_no_type = []
    for g in [x for x in gt_intermediates if x["expected_answer"] == "NONE" and not x["gt_type_list_f"]][:30]:
        ev_text = panel_by_idx[g["index"]]["event_text"]
        p = f"Events:\n{ev_text}\nReturn all downbeat (DB) timestamps, or NONE if none exist. Output only the list or NONE."
        gen = ask_qwen(backbone, p, max_new_tokens=32)
        e_no_type.append(float(gen["text"].strip().upper() == "NONE"))
    results["phase1_E_empty_set"] = {
        "explicit_empty_acc": float(np.mean(e_empty_explicit)) if e_empty_explicit else None,
        "explicit_empty_n": len(e_empty_explicit),
        "no_temporal_match_acc": float(np.mean(e_no_temp)) if e_no_temp else None,
        "no_temporal_match_n": len(e_no_temp),
        "no_type_match_acc": float(np.mean(e_no_type)) if e_no_type else None,
        "no_type_match_n": len(e_no_type),
    }
    print("  I-E:", results["phase1_E_empty_set"], flush=True)

    (OUT_DIR / "phase1_phase3_results.json").write_text(json.dumps(results, indent=2))
    print(f"Saved {OUT_DIR / 'phase1_phase3_results.json'}", flush=True)


if __name__ == "__main__":
    main()
