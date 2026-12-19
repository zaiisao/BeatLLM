#!/usr/bin/env python3
"""Evaluate O2-250 and SIS Arms A, B, C on relational (direct & structured) and dev_5s/10s/20s/30s panels."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import time

import numpy as np
import torch

from beatllm.adapters.multistream import FullResolutionRhythmAdapter
from beatllm.backbones.qwen import generate as qwen_generate, load_qwen
from beatllm.encoders.base import FeatureStream, MusicalFeatures
from beatllm.evaluation.metrics import event_metrics
from beatllm.evaluation.parsing import parse_joint_events, parse_timestamp_list
from beatllm.model import BeatLLM
from beatllm.representations.temporal import AnchorConfig, compose_question_embeddings, interleave_explicit_anchors
from beatllm.tasks import question_for
from beatllm.training import load_checkpoint

QWEN_PATH = (
    "/disk3/hf_cache/mir_llm_embedding_poc_v2/hub/models--Qwen--Qwen3.5-9B/"
    "snapshots/c202236235762e1c871ad0ccb60c8ee5ba337b9a"
)
PANELS = {
    "relational": Path("experiments/qc_retrieval/manifests/eval_relational.jsonl"),
    "dev_5s": Path("/disk3/jaehoon/BeatLLM-migration/artifacts/long_context_official/development_5s.jsonl"),
    "dev_10s": Path("/disk3/jaehoon/BeatLLM-migration/artifacts/long_context_official/development_10s.jsonl"),
    "dev_20s": Path("/disk3/jaehoon/BeatLLM-migration/artifacts/long_context_official/development_20s.jsonl"),
    "dev_30s": Path("/disk3/jaehoon/BeatLLM-migration/artifacts/long_context_official/development_30s.jsonl"),
}
SEALED_CORPORA = {"gtzan"}


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text().splitlines() if l.strip()]


def load_feature_cache(path: str | Path, *, device: str | torch.device = "cpu") -> MusicalFeatures:
    with np.load(Path(path), allow_pickle=False) as archive:
        info = json.loads(str(archive["__metadata_json"].item()))
        streams = {}
        for name, spec in info["streams"].items():
            values = torch.as_tensor(np.array(archive[f"{name}__values"], copy=True), device=device)
            times = torch.as_tensor(np.array(archive[f"{name}__times_s"], copy=True), device=device)
            valid = (
                torch.as_tensor(np.array(archive[f"{name}__valid"], copy=True), device=device).bool()
                if spec["has_valid"]
                else None
            )
            streams[name] = FeatureStream(values, times, valid, name, spec.get("metadata", {}))
        features = MusicalFeatures(
            streams, info["frame_rate_hz"], info["duration_s"],
            info["excerpt_start_s"], info["schema_version"],
            info["encoder"], info["encoder_revision"],
            {**info.get("metadata", {}), "source_hash": info.get("source_hash")},
        )
    features.validate()
    return features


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


def format_hint(task: str, mode: str) -> str:
    is_beat = task in {"first_after", "last_before"}
    type_lbl = "BEATS" if is_beat else "DOWNBEATS"
    if mode == "structured_B":
        if task == "nearest_downbeat":
            return "\nRespond using ONLY this exact format:\nDOWNBEATS: <comma-separated timestamps or NONE>\nPREVIOUS_DOWNBEAT: <timestamp or NONE>\nNEXT_DOWNBEAT: <timestamp or NONE>\nANSWER: <single timestamp to two decimals or NONE>"
        filt_lbl = "AFTER_REFERENCE" if task in {"first_after", "next_downbeat"} else "BEFORE_REFERENCE"
        return f"\nRespond using ONLY this exact format:\n{type_lbl}: <comma-separated timestamps or NONE>\n{filt_lbl}: <comma-separated timestamps or NONE>\nANSWER: <single timestamp to two decimals or NONE>"
    if mode == "structured_C":
        prev_lbl = "PREVIOUS_BEAT" if is_beat else "PREVIOUS_DOWNBEAT"
        next_lbl = "NEXT_BEAT" if is_beat else "NEXT_DOWNBEAT"
        return f"\nRespond using ONLY this exact format:\n{prev_lbl}: <timestamp or NONE>\n{next_lbl}: <timestamp or NONE>\nANSWER: <single timestamp to two decimals or NONE>"
    return ""


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--arm", required=True)
    parser.add_argument("--ckpt", type=Path, required=True)
    parser.add_argument("--panel", required=True, choices=list(PANELS.keys()))
    parser.add_argument("--mode", default="direct", choices=["direct", "structured_B", "structured_C"])
    parser.add_argument("--max-rows", type=int, default=0)
    parser.add_argument("--out-file", type=Path, required=True)
    args = parser.parse_args()

    rows = read_jsonl(PANELS[args.panel])
    if args.max_rows > 0:
        rows = rows[:args.max_rows]

    backbone = load_qwen(
        QWEN_PATH, revision="c202236235762e1c871ad0ccb60c8ee5ba337b9a",
        dtype="bfloat16", device_map="cuda:0", local_files_only=True,
    )
    backbone.freeze()
    device = backbone.embedding_layer.weight.device
    hidden_size = int(backbone.embedding_layer.weight.shape[1])

    adapter = FullResolutionRhythmAdapter(
        transformer_dim=1024, grid_dim=101, subgrid_dim=536,
        llm_dim=hidden_size, width=256, heads=8, layers=2,
    ).to(device)
    load_checkpoint(args.ckpt, adapter=adapter, mode="weights_only", strict=True, map_location=device)
    adapter.eval()

    anchor_config = AnchorConfig(frame_rate_hz=50.0, decimals=2, coordinate_version="v2_crop_relative")
    model = BeatLLM(adapter, backbone, anchor_config, temporal_mode="explicit_anchor", anchor_embedding_mode="native")

    args.out_file.parent.mkdir(parents=True, exist_ok=True)
    t_start = time.perf_counter()

    with args.out_file.open("w") as out_f:
        for i, row in enumerate(rows):
            if row.get("corpus", "").lower() in SEALED_CORPORA or row.get("split") != "development":
                raise RuntimeError("refusing non-development or sealed row")
            dur_s = float(row.get("crop_duration_s", row["duration_s"]))
            task = str(row["task"])
            q = str(row.get("question") or row.get("instruction") or question_for(task))
            if args.panel == "relational" and args.mode != "direct":
                q = q + format_hint(task, args.mode)

            max_toks = 64
            if args.panel == "relational" and args.mode == "structured_B":
                max_toks = 384 if dur_s >= 20.0 else 256
            elif args.panel == "relational" and args.mode == "structured_C":
                max_toks = 96
            elif task in {"beat_list", "downbeat_list", "joint_list"}:
                max_toks = 1200 if dur_s >= 20.0 else 512

            feat = load_feature_cache(row["feature_cache"], device=device)
            t0 = time.perf_counter()
            with torch.inference_mode():
                fl, ft, al, at = model.adapter_inputs(feat)
                musical = interleave_explicit_anchors(fl, ft, al, at, backbone.tokenizer, backbone.embedding_layer, anchor_config)
                q_ids = backbone.chat_ids([{"role": "user", "content": q}], enable_thinking=False, add_generation_prompt=True)
                inp = compose_question_embeddings(musical, q_ids, backbone.embedding_layer)
                gen = qwen_generate(backbone, inp, attention_mask=torch.ones(inp.shape[:2], dtype=torch.long, device=device), max_new_tokens=max_toks, do_sample=False)
            lat_s = time.perf_counter() - t0

            rec = {
                "arm": args.arm, "panel": args.panel, "mode": args.mode,
                "recording_id": row["recording_id"], "duration_s": dur_s, "task": task,
                "held_out_formulation": bool(row.get("held_out_formulation", False)),
                "reference_time_s": row.get("reference_time_s"),
                "raw_response": gen["text"], "eos": bool(gen["eos"]),
                "truncated": bool(gen["truncated"]),
                "generation_tokens": int(gen["generated_tokens"]),
                "latency_s": lat_s,
            }

            if args.panel == "relational":
                raw = gen["text"].strip()
                if args.mode != "direct":
                    m_ans = re.search(r"ANSWER:\s*([^\n]+)", raw, re.IGNORECASE)
                    ans_str = m_ans.group(1).strip() if m_ans else ""
                    has_ans = bool(m_ans)
                else:
                    ans_str = raw
                    has_ans = True
                expected = str(row["target_response"]).strip()
                _, exp_none, exp_val = parse_single_ts(expected)
                strict, pred_none, pred_val = parse_single_ts(ans_str)
                exact = (exp_none and pred_none) or (exp_val is not None and pred_val is not None and abs(pred_val - exp_val) < 1e-6)
                w50 = bool(pred_none) if exp_none else bool(pred_val is not None and exp_val is not None and abs(pred_val - exp_val) <= 0.050 + 1e-6)
                rec.update({
                    "expected_answer": expected, "parsed_answer": ans_str,
                    "is_none_target": bool(exp_none), "within_50ms": bool(w50),
                    "exact_match": bool(exact), "strict_valid": bool(has_ans and strict and gen["eos"]),
                })
            elif task in {"beat_list", "downbeat_list", "joint_list"}:
                tb = [int(x) for x in row["target_frames"]]
                td = [int(x) for x in row["target_downbeat_frames"]] if row.get("target_downbeat_frames") is not None else None
                if task == "joint_list":
                    p = parse_joint_events(gen["text"], duration_s=dur_s, frame_rate_hz=50.0, eos=gen["eos"])
                    pb, pd = list(p.recoverable_beats), list(p.recoverable_downbeats)
                else:
                    p = parse_timestamp_list(gen["text"], duration_s=dur_s, frame_rate_hz=50.0, eos=gen["eos"])
                    pb = list(p.recoverable_frames) if task == "beat_list" else []
                    pd = list(p.recoverable_frames) if task == "downbeat_list" else []
                rec["strict_valid"] = bool(p.strict_valid)
                rec["scores"] = {}
                if task in {"beat_list", "joint_list"}:
                    rec["scores"]["beat"] = {str(ms): s.__dict__ for ms, s in event_metrics(tb, pb, frame_rate_hz=50.0).items()}
                if task in {"downbeat_list", "joint_list"} and td is not None:
                    rec["scores"]["downbeat"] = {str(ms): s.__dict__ for ms, s in event_metrics(td, pd, frame_rate_hz=50.0).items()}
            out_f.write(json.dumps(rec) + "\n")
            if (i + 1) % 150 == 0 or (i + 1) == len(rows):
                print(f"[{args.arm}|{args.panel}|{args.mode}] {i+1}/{len(rows)} elapsed={time.perf_counter()-t_start:.1f}s", flush=True)

    print(f"[{args.arm}|{args.panel}|{args.mode}] DONE in {time.perf_counter()-t_start:.1f}s", flush=True)


if __name__ == "__main__":
    main()
