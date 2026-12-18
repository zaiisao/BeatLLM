#!/usr/bin/env python3
"""Evaluate one arm (O2_250, A, B, C, D) or causal control on BeatLLM panels."""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import re
import time

import numpy as np
import torch

from _common import load_features_for_row
from beatllm.adapters.multistream import FullResolutionRhythmAdapter
from beatllm.adapters.retrieval import ResidualCrossAttentionRetriever
from beatllm.backbones.qwen import load_qwen
from beatllm.data.datasets import SEALED_CORPORA, model_input_row, read_jsonl
from beatllm.evaluation.metrics import event_metrics
from beatllm.evaluation.parsing import parse_joint_events, parse_timestamp_list
from beatllm.model import BeatLLM
from beatllm.representations.temporal import AnchorConfig
from beatllm.tasks import question_for
from beatllm.training import load_checkpoint

O2_250_CKPT = Path(
    "/disk3/jaehoon/BeatLLM-migration/length-agnostic-temporal-grounding/"
    "research/continuation_optimizer_audit/runs/O2/step-000250.pt"
)
QWEN_PATH = (
    "/disk3/hf_cache/mir_llm_embedding_poc_v2/hub/models--Qwen--Qwen3.5-9B/"
    "snapshots/c202236235762e1c871ad0ccb60c8ee5ba337b9a"
)

PANELS = {
    "relational": (Path("experiments/qc_retrieval/manifests/eval_relational.jsonl"), None),
    "dev_5s": (Path("/disk3/jaehoon/BeatLLM-migration/artifacts/long_context_official/development_5s.jsonl"), None),
    "dev_10s": (Path("/disk3/jaehoon/BeatLLM-migration/artifacts/long_context_official/development_10s.jsonl"), None),
    "dev_20s": (Path("/disk3/jaehoon/BeatLLM-migration/artifacts/long_context_official/development_20s.jsonl"), None),
    "dev_30s": (Path("/disk3/jaehoon/BeatLLM-migration/artifacts/long_context_official/development_30s.jsonl"), None),
    "dev_829": (
        Path("/disk3/jaehoon/BeatLLM-migration/artifacts/manifests/dev_829.jsonl"),
        Path("/disk3/jaehoon/BeatLLM-migration/artifacts/explore_this_explicit_anchor_full_fold0_v1"),
    ),
}


def parse_single_timestamp(text: str) -> tuple[bool, bool, float | None]:
    """Return (is_valid, is_none, value_s)."""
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


def parse_first_number(text: str) -> float | None:
    m = re.search(r"(-?\d+(?:\.\d+)?)", str(text))
    if not m:
        return None
    val = float(m.group(1))
    return val if np.isfinite(val) else None


def build_wrong_question(question: str, ref_time_s: float | None, duration_s: float) -> str:
    if ref_time_s is None:
        return "What is the first beat strictly after 0.20 seconds? Give its excerpt-relative timestamp to two decimals, or NONE."
    wrong_t = round((ref_time_s + max(1.0, duration_s / 2.0)) % max(duration_s, 1.0), 2)
    if abs(wrong_t - ref_time_s) < 0.5:
        wrong_t = round(max(0.0, duration_s - 0.20) if ref_time_s < duration_s / 2 else 0.20, 2)
    replaced = re.sub(r"\d+\.\d{2}", f"{wrong_t:.2f}", question, count=1)
    if replaced == question:
        return f"What is the first beat strictly after {wrong_t:.2f} seconds? Give its excerpt-relative timestamp to two decimals, or NONE."
    return replaced


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--arm", required=True, choices=["O2_250", "A", "B", "C", "D"])
    parser.add_argument("--panel", required=True, choices=list(PANELS.keys()))
    parser.add_argument("--control", default="actual", choices=["actual", "wrong_question", "null_question", "donor", "zero_audio"])
    parser.add_argument("--max-rows", type=int, default=0)
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--out-file", type=Path, required=True)
    args = parser.parse_args()

    manifest_path, cache_root = PANELS[args.panel]
    rows = read_jsonl(manifest_path)
    if args.max_rows > 0:
        rows = rows[:args.max_rows]

    backbone = load_qwen(
        QWEN_PATH,
        revision="c202236235762e1c871ad0ccb60c8ee5ba337b9a",
        dtype="bfloat16",
        device_map="cuda:0",
        local_files_only=True,
    )
    device = backbone.embedding_layer.weight.device
    hidden_size = int(backbone.embedding_layer.weight.shape[1])
    adapter = FullResolutionRhythmAdapter(
        transformer_dim=1024, grid_dim=101, subgrid_dim=536,
        llm_dim=hidden_size, width=256, heads=8, layers=2,
    ).to(device)
    retriever = None
    if args.arm in {"B", "C"}:
        retriever = ResidualCrossAttentionRetriever(
            width=256, heads=8, llm_dim=hidden_size,
            init_alpha=0.01, init_out_std=0.01,
        ).to(device)

    ckpt_path = O2_250_CKPT if args.arm == "O2_250" else Path(f"experiments/qc_retrieval/runs/arm_{args.arm}/step-000250.pt")
    extra_modules = {"retriever": retriever} if retriever is not None else None
    load_checkpoint(ckpt_path, adapter=adapter, mode="weights_only", strict=True, map_location=device, extra_modules=extra_modules)

    adapter.eval()
    if retriever is not None:
        retriever.eval()

    model = BeatLLM(
        adapter,
        backbone,
        AnchorConfig(frame_rate_hz=50.0, decimals=2, coordinate_version="v2_crop_relative"),
        temporal_mode="explicit_anchor",
        anchor_embedding_mode="native",
        retriever=retriever,
        question_conditioned=(args.arm == "C"),
        question_first=(args.arm == "D"),
    )

    # Build deterministic donor mapping (same duration, different recording) if needed
    donor_map = {}
    if args.control == "donor":
        by_dur = defaultdict(list)
        for r in rows:
            d = round(float(r.get("crop_duration_s", r["duration_s"])), 2)
            by_dur[d].append(r)
        for d, group in by_dur.items():
            recs = list(dict.fromkeys(r["recording_id"] for r in group))
            rec_to_row = {r["recording_id"]: r for r in group}
            for i, rec in enumerate(recs):
                donor_rec = recs[(i + len(recs) // 2) % len(recs)] if len(recs) > 1 else rec
                donor_map[rec] = rec_to_row[donor_rec]

    args.out_file.parent.mkdir(parents=True, exist_ok=True)
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    results = []
    t_start = time.perf_counter()
    with args.out_file.open("w") as out_f:
        for idx, row in enumerate(rows):
            if row.get("corpus", "").lower() in SEALED_CORPORA:
                raise RuntimeError("refusing sealed GTZAN row")
            if row.get("split") != "development":
                raise RuntimeError("refusing non-development row")
            input_row = model_input_row(row)
            features = load_features_for_row(input_row, cache_root=cache_root, device=device)
            task = str(row.get("task", "beat_list"))
            question = str(input_row.get("question") or input_row.get("instruction") or question_for(task))
            dur_s = float(row.get("crop_duration_s", row["duration_s"]))

            cond = "actual"
            donor_features = None
            retrieval_question = None
            null_q = False
            if args.control == "wrong_question":
                retrieval_question = build_wrong_question(question, row.get("reference_time_s"), dur_s)
            elif args.control == "null_question":
                null_q = True
            elif args.control == "donor":
                cond = "donor"
                donor_row = donor_map[row["recording_id"]]
                donor_features = load_features_for_row(model_input_row(donor_row), cache_root=cache_root, device=device)
            elif args.control == "zero_audio":
                cond = "time_only"

            max_toks = args.max_new_tokens
            if dur_s >= 20.0 and task in {"beat_list", "downbeat_list", "joint_list"}:
                max_toks = max(max_toks, 1200)

            t0 = time.perf_counter()
            gen = model.generate(
                features,
                question,
                max_new_tokens=max_toks,
                enable_thinking=False,
                condition=cond,
                donor_features=donor_features,
                retrieval_question=retrieval_question,
                null_question_retrieval=null_q,
            )
            lat_s = time.perf_counter() - t0

            rec = {
                "arm": args.arm,
                "panel": args.panel,
                "control": args.control,
                "recording_id": row["recording_id"],
                "corpus": row["corpus"],
                "duration_s": dur_s,
                "task": task,
                "held_out_formulation": bool(row.get("held_out_formulation", False)),
                "reference_time_s": row.get("reference_time_s"),
                "question": question,
                "raw_response": gen["raw_text"],
                "response": gen["text"],
                "eos": bool(gen["eos"]),
                "truncated": bool(gen["truncated"]),
                "input_tokens": int(gen["input_tokens"]),
                "generation_tokens": int(gen["generated_tokens"]),
                "latency_s": lat_s,
            }
            if args.control == "donor":
                rec["donor_recording_id"] = donor_map[row["recording_id"]]["recording_id"]
                rec["donor_target"] = donor_map[row["recording_id"]].get("target_response")

            if task in {"beat_list", "downbeat_list", "joint_list"}:
                target_beats = [int(x) for x in row["target_frames"]]
                target_downbeats = [int(x) for x in row["target_downbeat_frames"]] if row.get("target_downbeat_frames") is not None else None
                if task == "joint_list":
                    parsed = parse_joint_events(gen["text"], duration_s=features.duration_s, frame_rate_hz=50.0, eos=gen["eos"])
                    pred_b, pred_d = list(parsed.recoverable_beats), list(parsed.recoverable_downbeats)
                else:
                    parsed = parse_timestamp_list(gen["text"], duration_s=features.duration_s, frame_rate_hz=50.0, eos=gen["eos"])
                    pred_b = list(parsed.recoverable_frames) if task == "beat_list" else []
                    pred_d = list(parsed.recoverable_frames) if task == "downbeat_list" else []
                rec["strict_valid"] = bool(parsed.strict_valid)
                rec["scores"] = {}
                if task in {"beat_list", "joint_list"}:
                    rec["scores"]["beat"] = {
                        str(ms): s.__dict__
                        for ms, s in event_metrics(target_beats, pred_b, frame_rate_hz=50.0).items()
                    }
                    rec["beat_count_error"] = len(pred_b) - len(target_beats)
                if task in {"downbeat_list", "joint_list"} and target_downbeats is not None:
                    rec["scores"]["downbeat"] = {
                        str(ms): s.__dict__
                        for ms, s in event_metrics(target_downbeats, pred_d, frame_rate_hz=50.0).items()
                    }
                    rec["downbeat_count_error"] = len(pred_d) - len(target_downbeats)
            elif task in {"first_after", "last_before", "next_downbeat", "previous_downbeat", "nearest_downbeat"}:
                expected = str(row["target_response"]).strip()
                exp_valid, exp_none, exp_val = parse_single_timestamp(expected)
                pred_valid, pred_none, pred_val = parse_single_timestamp(gen["text"])
                rec["expected_answer"] = expected
                rec["strict_valid"] = bool(gen["eos"] and pred_valid)
                rec["exact_match"] = (gen["text"].strip().casefold() == expected.casefold()) or (
                    exp_none and pred_none
                ) or (
                    exp_val is not None and pred_val is not None and abs(exp_val - pred_val) < 1e-6
                )
                if exp_none:
                    rec["within_50ms"] = bool(pred_none)
                    rec["abs_error_ms"] = None
                else:
                    rec["within_50ms"] = bool(pred_val is not None and exp_val is not None and abs(pred_val - exp_val) <= 0.050 + 1e-6)
                    rec["abs_error_ms"] = (abs(pred_val - exp_val) * 1000.0) if (pred_val is not None and exp_val is not None) else None
                rec["is_none_target"] = exp_none
            else:
                expected = str(row.get("target_response", row.get("target_text", ""))).strip()
                rec["expected_answer"] = expected
                rec["strict_valid"] = bool(gen["eos"])
                norm_pred = re.sub(r"\s+", " ", gen["text"].strip().casefold()).rstrip(" .,:;\n")
                norm_exp = re.sub(r"\s+", " ", expected.casefold()).rstrip(" .,:;\n")
                rec["exact_match"] = (norm_pred == norm_exp)
                exp_num = parse_first_number(expected)
                pred_num = parse_first_number(gen["text"])
                rec["expected_num"] = exp_num
                rec["pred_num"] = pred_num
                if task == "beats_per_complete_bar" and exp_num is not None and pred_num is not None:
                    rec["first_num_match"] = (round(exp_num) == round(pred_num))
                if task == "overall_tempo" and exp_num is not None and pred_num is not None:
                    rec["tempo_abs_error"] = abs(pred_num - exp_num)
                    rec["tempo_within_4pct"] = (abs(pred_num - exp_num) <= 0.04 * exp_num)

            out_f.write(json.dumps(rec) + "\n")
            results.append(rec)
            if (idx + 1) % 50 == 0 or (idx + 1) == len(rows):
                print(f"[{args.arm}|{args.panel}|{args.control}] {idx+1}/{len(rows)} elapsed={time.perf_counter()-t_start:.1f}s", flush=True)

    peak_gib = torch.cuda.max_memory_allocated() / (1024 ** 3) if torch.cuda.is_available() else 0.0
    print(f"[{args.arm}|{args.panel}|{args.control}] FINISHED {len(results)} rows in {time.perf_counter()-t_start:.1f}s, peak={peak_gib:.2f} GiB", flush=True)


if __name__ == "__main__":
    main()
