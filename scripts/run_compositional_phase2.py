#!/usr/bin/env python3
"""Phase II: Compositional Reasoning (R1 single-pass structured, R2 sequential, R3 oracle, R4 single-error correction) on all 600 questions."""
from __future__ import annotations

import json
from pathlib import Path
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
B64_PATH = Path("experiments/constrained_event_selection_audit/gt/B64.jsonl")
OUT_DIR = Path("experiments/atomic_temporal_reasoning_audit")


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text().splitlines() if l.strip()]


def parse_events(event_text: str) -> tuple[list[int], list[int]]:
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


def parse_single_ts(text: str) -> tuple[bool, bool, float | None]:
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


def score_w50(pred_str: str, expected_str: str) -> tuple[bool, bool, bool]:
    _, exp_none, exp_val = parse_single_ts(expected_str)
    strict, pred_none, pred_val = parse_single_ts(pred_str)
    if exp_none:
        return pred_none, pred_none, strict
    exact = (pred_val is not None and exp_val is not None and abs(pred_val - exp_val) < 1e-6)
    w50 = (pred_val is not None and exp_val is not None and abs(pred_val - exp_val) <= 0.050 + 1e-6)
    return w50, exact, strict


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
    b64_by_idx = {r["index"]: r for r in read_jsonl(B64_PATH)}

    backbone = load_qwen(
        QWEN_PATH, revision="c202236235762e1c871ad0ccb60c8ee5ba337b9a",
        dtype="bfloat16", device_map="cuda:0", local_files_only=True,
    )
    backbone.freeze()

    r1_rows = []
    r1_out = OUT_DIR / "R1_single_pass.jsonl"
    t_start = time.perf_counter()

    # R1: Single-pass structured reasoning on all 600 questions
    print("Running R1 (single-pass structured reasoning) on all 600 questions...", flush=True)
    with r1_out.open("w") as f:
        for i, r in enumerate(panel):
            task = r["task"]
            ev_text = r["event_text"]
            ref_s = float(r["reference_time_s"])
            if task in {"first_after", "last_before"}:
                type_lbl = "BEATS"
                filt_lbl = "AFTER_REF" if task == "first_after" else "BEFORE_REF"
                fmt = f"{type_lbl}: <comma-separated timestamps or NONE>\n{filt_lbl}: <comma-separated timestamps or NONE>\nANSWER: <single timestamp to two decimals or NONE>"
            elif task in {"next_downbeat", "previous_downbeat"}:
                type_lbl = "DOWNBEATS"
                filt_lbl = "AFTER_REF" if task == "next_downbeat" else "BEFORE_REF"
                fmt = f"{type_lbl}: <comma-separated timestamps or NONE>\n{filt_lbl}: <comma-separated timestamps or NONE>\nANSWER: <single timestamp to two decimals or NONE>"
            else:
                fmt = "DOWNBEATS: <comma-separated timestamps or NONE>\nANSWER: <single timestamp to two decimals or NONE>"

            prompt = (
                f"Events in this excerpt (timestamp: B for beat, DB for downbeat; downbeats also count as beats):\n{ev_text}\n\n"
                f"Question: {r['question']}\n"
                f"Respond using ONLY this exact format (no extra explanation):\n{fmt}"
            )
            gen = ask_qwen(backbone, prompt, max_new_tokens=200)
            raw = gen["text"].strip()
            m_ans = re.search(r"ANSWER:\s*([^\n]+)", raw, re.IGNORECASE)
            ans_str = m_ans.group(1).strip() if m_ans else ""
            w50, exact, strict = score_w50(ans_str, r["expected_answer"])
            rec = {
                "index": r["index"],
                "recording_id": r["recording_id"],
                "duration_s": r["duration_s"],
                "task": task,
                "held_out_formulation": r["held_out_formulation"],
                "expected_answer": r["expected_answer"],
                "raw_response": raw,
                "parsed_answer": ans_str,
                "has_answer_field": bool(m_ans),
                "eos": bool(gen["eos"]),
                "truncated": bool(gen["truncated"]),
                "generation_tokens": int(gen["generated_tokens"]),
                "latency_s": float(gen["latency_s"]),
                "within_50ms": bool(w50),
                "exact_match": bool(exact),
                "strict_valid": bool(m_ans and strict and gen["eos"]),
            }
            f.write(json.dumps(rec) + "\n")
            r1_rows.append(rec)
            if (i + 1) % 150 == 0 or (i + 1) == len(panel):
                print(f"[R1] {i+1}/{len(panel)} w50={np.mean([x['within_50ms'] for x in r1_rows]):.4f} elapsed={time.perf_counter()-t_start:.1f}s", flush=True)

    # R2, R3, R4 on a 150-row stratified subset (30 per task) for fast, exact bottleneck attribution
    rng_idx = []
    by_task = {}
    for r in panel:
        by_task.setdefault(r["task"], []).append(r)
    for t in sorted(by_task.keys()):
        rng_idx.extend(by_task[t][:30])

    print(f"Running R2 (sequential), R3 (oracle intermediates), R4 (single-error correction) on {len(rng_idx)} rows...", flush=True)
    seq_rows = []
    for i, r in enumerate(rng_idx):
        beats, dbs = parse_events(r["event_text"])
        task = r["task"]
        ref_s = float(r["reference_time_s"])
        is_beat = task in {"first_after", "last_before"}
        gt_type = beats if is_beat else dbs
        gt_type_str = ", ".join(f"{f/50.0:.2f}" for f in gt_type) if gt_type else "NONE"
        want_after = task in {"first_after", "next_downbeat"}
        op_str = "strictly greater than" if want_after else "strictly less than"
        word_ext = "smallest (earliest)" if want_after else "largest (latest)"

        # Step 1 (model): Event-type filter
        p1 = f"Events (timestamp: B for beat, DB for downbeat; downbeats also count as beats):\n{r['event_text']}\n\nReturn all {'beat' if is_beat else 'downbeat (DB)'} timestamps as a comma-separated list to two decimals, or NONE. Output only the list."
        g1 = ask_qwen(backbone, p1, max_new_tokens=160)
        s1_out = g1["text"].strip()

        if task == "nearest_downbeat":
            # R2: model step 1 -> model nearest
            p_r2 = f"Values: {s1_out}\nReference: {ref_s:.2f}\nReturn the single value closest to the reference (ties: smaller value). Output only the number or NONE."
            g_r2 = ask_qwen(backbone, p_r2, max_new_tokens=32)
            r2_w50, _, _ = score_w50(g_r2["text"], r["expected_answer"])

            # R3: oracle step 1 -> model nearest
            p_r3 = f"Values: {gt_type_str}\nReference: {ref_s:.2f}\nReturn the single value closest to the reference (ties: smaller value). Output only the number or NONE."
            g_r3 = ask_qwen(backbone, p_r3, max_new_tokens=32)
            r3_w50, _, _ = score_w50(g_r3["text"], r["expected_answer"])

            seq_rows.append({
                "index": r["index"], "task": task, "expected_answer": r["expected_answer"],
                "r2_w50": bool(r2_w50), "r3_w50": bool(r3_w50),
                "r4_fix_type_w50": bool(r3_w50), "r4_fix_temp_w50": bool(r2_w50),
            })
        else:
            gt_temp = [f for f in gt_type if (f/50.0 > ref_s + 1e-6 if want_after else f/50.0 < ref_s - 1e-6)]
            gt_temp_str = ", ".join(f"{f/50.0:.2f}" for f in gt_temp) if gt_temp else "NONE"

            # R2: model s1 -> model s2 -> model s3
            p2 = f"Values: {s1_out}\nReference: {ref_s:.2f}\nReturn all values {op_str} the reference as a comma-separated list, or NONE. Output only the list."
            g2 = ask_qwen(backbone, p2, max_new_tokens=160)
            s2_out = g2["text"].strip()
            p3 = f"Values: {s2_out}\nReturn the single {word_ext} value, or NONE. Output only the number or NONE."
            g3 = ask_qwen(backbone, p3, max_new_tokens=32)
            r2_w50, _, _ = score_w50(g3["text"], r["expected_answer"])

            # R3: oracle s1, oracle s2 -> model s3
            p3_orc = f"Values: {gt_temp_str}\nReturn the single {word_ext} value, or NONE. Output only the number or NONE."
            g3_orc = ask_qwen(backbone, p3_orc, max_new_tokens=32)
            r3_w50, _, _ = score_w50(g3_orc["text"], r["expected_answer"])

            # R4a: fix step 1 only (oracle s1 -> model s2 -> model s3)
            p2_fix1 = f"Values: {gt_type_str}\nReference: {ref_s:.2f}\nReturn all values {op_str} the reference as a comma-separated list, or NONE. Output only the list."
            g2_fix1 = ask_qwen(backbone, p2_fix1, max_new_tokens=160)
            p3_fix1 = f"Values: {g2_fix1['text'].strip()}\nReturn the single {word_ext} value, or NONE. Output only the number or NONE."
            g3_fix1 = ask_qwen(backbone, p3_fix1, max_new_tokens=32)
            r4a_w50, _, _ = score_w50(g3_fix1["text"], r["expected_answer"])

            seq_rows.append({
                "index": r["index"], "task": task, "expected_answer": r["expected_answer"],
                "r2_w50": bool(r2_w50), "r3_w50": bool(r3_w50),
                "r4_fix_type_w50": bool(r4a_w50), "r4_fix_temp_w50": bool(r3_w50),
            })

        if (i + 1) % 50 == 0 or (i + 1) == len(rng_idx):
            print(f"[R2-R4] {i+1}/{len(rng_idx)} R2={np.mean([x['r2_w50'] for x in seq_rows]):.3f} R3={np.mean([x['r3_w50'] for x in seq_rows]):.3f} R4_fix_type={np.mean([x['r4_fix_type_w50'] for x in seq_rows]):.3f}", flush=True)

    (OUT_DIR / "R2_R3_R4_sequential.jsonl").write_text("\n".join(json.dumps(x) for x in seq_rows) + "\n")

    # Summary + R0 comparison
    r0_w50 = np.mean([b64_by_idx[r["index"]]["w50"] for r in panel])
    r1_w50 = np.mean([x["within_50ms"] for x in r1_rows])
    summary = {
        "R0_B64_w50": float(r0_w50),
        "R1_single_pass_w50": float(r1_w50),
        "R1_minus_R0": float(r1_w50 - r0_w50),
        "R1_strict_valid": float(np.mean([x["strict_valid"] for x in r1_rows])),
        "R1_mean_gen_tokens": float(np.mean([x["generation_tokens"] for x in r1_rows])),
        "R1_mean_latency_s": float(np.mean([x["latency_s"] for x in r1_rows])),
        "R2_sequential_w50_150": float(np.mean([x["r2_w50"] for x in seq_rows])),
        "R3_oracle_interm_w50_150": float(np.mean([x["r3_w50"] for x in seq_rows])),
        "R4_fix_type_w50_150": float(np.mean([x["r4_fix_type_w50"] for x in seq_rows])),
        "R4_fix_temp_w50_150": float(np.mean([x["r4_fix_temp_w50"] for x in seq_rows])),
        "R0_w50_same_150": float(np.mean([b64_by_idx[x["index"]]["w50"] for x in seq_rows])),
        "R1_w50_same_150": float(np.mean([r1_rows[x["index"]]["within_50ms"] for x in seq_rows])),
    }
    (OUT_DIR / "phase2_summary.json").write_text(json.dumps(summary, indent=2))
    print("Phase II summary:", json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
