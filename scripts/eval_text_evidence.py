#!/usr/bin/env python3
"""Evaluate frozen Qwen on textual event lists: E1 (GT), E3 (Native), E5 (O2-250), E7 (Local Native)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import time

import numpy as np
import torch

from beatllm.backbones.qwen import generate as qwen_generate, load_qwen
from beatllm.tasks import BeatEvent, format_joint, quantize_time

QWEN_PATH = (
    "/disk3/hf_cache/mir_llm_embedding_poc_v2/hub/models--Qwen--Qwen3.5-9B/"
    "snapshots/c202236235762e1c871ad0ccb60c8ee5ba337b9a"
)
REL_MANIFEST = Path("experiments/qc_retrieval/manifests/eval_relational.jsonl")
CROP_EVENTS = Path("experiments/matched_evidence_audit/matched_crop_events.jsonl")
OUT_DIR = Path("experiments/matched_evidence_audit")


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def parse_single_timestamp(text: str) -> tuple[bool, bool, float | None]:
    cleaned = re.sub(r"\s+", " ", str(text).strip()).rstrip(" .,:;\n")
    if cleaned.upper() == "NONE":
        return True, True, None
    m = re.search(r"(-?\d+(?:\.\d+)?)", cleaned)
    if not m:
        return False, False, None
    val = float(m.group(1))
    if not np.isfinite(val):
        return False, False, None
    return True, False, val


def format_window_joint(beats_s: list[float], dbs_s: list[float], lo: float, hi: float) -> str:
    db_frames = {quantize_time(t, 50.0) for t in dbs_s if lo - 1e-6 <= t <= hi + 1e-6}
    all_frames = sorted(
        ({quantize_time(t, 50.0) for t in beats_s if lo - 1e-6 <= t <= hi + 1e-6}) | db_frames
    )
    events = [BeatEvent(f, f in db_frames) for f in all_frames]
    return format_joint(events, frame_rate_hz=50.0, decimals=2, empty="NONE")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--condition", required=True, choices=["E1", "E3", "E5", "E7"])
    parser.add_argument("--window-s", type=float, default=None, help="Required for E7 (1, 2, or 4)")
    parser.add_argument("--out-file", type=Path, default=None)
    args = parser.parse_args()

    if args.condition == "E7" and args.window_s is None:
        raise ValueError("E7 requires --window-s")

    out_file = args.out_file or (
        OUT_DIR / (f"E7_w{int(args.window_s)}.jsonl" if args.condition == "E7" else f"{args.condition}.jsonl")
    )
    out_file.parent.mkdir(parents=True, exist_ok=True)

    rel_rows = read_jsonl(REL_MANIFEST)
    crop_map = {
        (c["recording_id"], int(c["start_frame"]), round(float(c["duration_s"]), 2)): c
        for c in read_jsonl(CROP_EVENTS)
    }

    backbone = load_qwen(
        QWEN_PATH,
        revision="c202236235762e1c871ad0ccb60c8ee5ba337b9a",
        dtype="bfloat16",
        device_map="cuda:0",
        local_files_only=True,
    )
    backbone.freeze()
    device = backbone.embedding_layer.weight.device

    t_start = time.perf_counter()
    results = []
    with out_file.open("w") as f:
        for idx, r in enumerate(rel_rows):
            key = (r["recording_id"], int(r["start_frame"]), round(float(r["duration_s"]), 2))
            ev = crop_map[key]
            dur_s = float(r["duration_s"])
            t_ref = float(r["reference_time_s"])
            question = r["question"]

            target_in_window = None
            if args.condition == "E1":
                ev_text = ev["gt_joint_text"]
                prompt_text = (
                    f"Events in this {dur_s:g}-second excerpt (timestamp: DB for downbeat, B for beat):\n"
                    f"{ev_text}\n\n{question}"
                )
            elif args.condition == "E3":
                ev_text = ev["native_joint_text"]
                prompt_text = (
                    f"Events in this {dur_s:g}-second excerpt (timestamp: DB for downbeat, B for beat):\n"
                    f"{ev_text}\n\n{question}"
                )
            elif args.condition == "E5":
                ev_text = ev["o2_joint_text"]
                prompt_text = (
                    f"Events in this {dur_s:g}-second excerpt (timestamp: DB for downbeat, B for beat):\n"
                    f"{ev_text}\n\n{question}"
                )
            else:  # E7
                lo = max(0.0, t_ref - args.window_s)
                hi = min(dur_s, t_ref + args.window_s)
                ev_text = format_window_joint(ev["native_beats_s"], ev["native_downbeats_s"], lo, hi)
                prompt_text = (
                    f"Events in this {dur_s:g}-second excerpt between {lo:.2f}s and {hi:.2f}s "
                    f"(timestamp: DB for downbeat, B for beat):\n"
                    f"{ev_text}\n\n{question}"
                )
                exp_valid, exp_none, exp_val = parse_single_timestamp(r["target_response"])
                target_in_window = True if exp_none else (exp_val is not None and lo - 1e-6 <= exp_val <= hi + 1e-6)

            input_ids = backbone.chat_ids(
                [{"role": "user", "content": prompt_text}],
                enable_thinking=False,
                add_generation_prompt=True,
            ).unsqueeze(0).to(device)
            inputs_embeds = backbone.embedding_layer(input_ids)
            attn_mask = torch.ones_like(input_ids, dtype=torch.long)

            t0 = time.perf_counter()
            with torch.inference_mode():
                gen = qwen_generate(
                    backbone, inputs_embeds, attention_mask=attn_mask,
                    max_new_tokens=64, do_sample=False,
                )
            lat_s = time.perf_counter() - t0

            expected = str(r["target_response"]).strip()
            exp_valid, exp_none, exp_val = parse_single_timestamp(expected)
            pred_valid, pred_none, pred_val = parse_single_timestamp(gen["text"])
            exact = (gen["text"].strip().casefold() == expected.casefold()) or (exp_none and pred_none) or (
                exp_val is not None and pred_val is not None and abs(pred_val - exp_val) < 1e-6
            )
            if exp_none:
                w50 = bool(pred_none)
                mae = None
            else:
                w50 = bool(pred_val is not None and exp_val is not None and abs(pred_val - exp_val) <= 0.050 + 1e-6)
                mae = (abs(pred_val - exp_val) * 1000.0) if (pred_val is not None and exp_val is not None) else None

            rec = {
                "condition": args.condition if args.window_s is None else f"E7_w{int(args.window_s)}",
                "window_s": args.window_s,
                "target_in_window": target_in_window,
                "recording_id": r["recording_id"],
                "corpus": r["corpus"],
                "duration_s": dur_s,
                "task": r["task"],
                "held_out_formulation": bool(r["held_out_formulation"]),
                "reference_time_s": t_ref,
                "question": question,
                "expected_answer": expected,
                "response": gen["text"],
                "raw_response": gen["raw_text"],
                "eos": bool(gen["eos"]),
                "truncated": bool(gen["truncated"]),
                "input_tokens": int(input_ids.shape[1]),
                "generation_tokens": int(gen["generated_tokens"]),
                "latency_s": lat_s,
                "strict_valid": bool(gen["eos"] and pred_valid),
                "exact_match": bool(exact),
                "within_50ms": bool(w50),
                "abs_error_ms": mae,
                "is_none_target": bool(exp_none),
            }
            f.write(json.dumps(rec) + "\n")
            results.append(rec)
            if (idx + 1) % 150 == 0 or (idx + 1) == len(rel_rows):
                print(
                    f"[{rec['condition']}] {idx+1}/{len(rel_rows)} "
                    f"w50={np.mean([x['within_50ms'] for x in results]):.4f} "
                    f"elapsed={time.perf_counter()-t_start:.1f}s",
                    flush=True,
                )


if __name__ == "__main__":
    main()
