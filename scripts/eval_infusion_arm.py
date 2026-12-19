#!/usr/bin/env python3
"""Evaluate Phase II infusion arms (A-E), causal controls, timestamp probes, and efficiency."""
from __future__ import annotations

import argparse
from collections import defaultdict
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
from beatllm.representations.infusion import (
    build_fused_musical_sequence,
    load_pruning_mask,
    make_random_matched_mask,
)
from beatllm.representations.temporal import AnchorConfig, compose_question_embeddings
from beatllm.tasks import question_for
from beatllm.training import load_checkpoint

QWEN_PATH = (
    "/disk3/hf_cache/mir_llm_embedding_poc_v2/hub/models--Qwen--Qwen3.5-9B/"
    "snapshots/c202236235762e1c871ad0ccb60c8ee5ba337b9a"
)
SEALED_CORPORA = {"gtzan"}

PANELS = {
    "relational": Path("experiments/qc_retrieval/manifests/eval_relational.jsonl"),
    "dev_5s": Path("/disk3/jaehoon/BeatLLM-migration/artifacts/long_context_official/development_5s.jsonl"),
    "dev_10s": Path("/disk3/jaehoon/BeatLLM-migration/artifacts/long_context_official/development_10s.jsonl"),
    "dev_20s": Path("/disk3/jaehoon/BeatLLM-migration/artifacts/long_context_official/development_20s.jsonl"),
    "dev_30s": Path("/disk3/jaehoon/BeatLLM-migration/artifacts/long_context_official/development_30s.jsonl"),
}


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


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


def parse_single_timestamp(text: str) -> tuple[bool, bool, float | None]:
    cleaned = re.sub(r"\s+", " ", str(text).strip()).rstrip(" .,:;\n")
    if cleaned.upper() == "NONE":
        return True, True, None
    m = re.search(r"(-?\d+(?:\.\d+)?)", cleaned)
    if not m:
        return False, False, None
    val = float(m.group(1))
    return (np.isfinite(val), False, val) if np.isfinite(val) else (False, False, None)


def parse_first_number(text: str) -> float | None:
    m = re.search(r"(-?\d+(?:\.\d+)?)", str(text))
    if not m:
        return None
    val = float(m.group(1))
    return val if np.isfinite(val) else None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--arm", required=True, choices=["A", "B", "C", "D", "E"])
    parser.add_argument("--ckpt", type=Path, required=True)
    parser.add_argument("--panel", required=True, choices=list(PANELS.keys()))
    parser.add_argument(
        "--control",
        default="actual",
        choices=["actual", "zero_infusion", "donor", "shuffled", "no_timestamp", "wrong_positions"],
    )
    parser.add_argument("--residual-scale", type=float, default=0.25)
    parser.add_argument("--max-rows", type=int, default=0)
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--measure-prefill", action="store_true")
    parser.add_argument("--out-file", type=Path, required=True)
    args = parser.parse_args()

    rows = read_jsonl(PANELS[args.panel])
    if args.max_rows > 0:
        rows = rows[:args.max_rows]

    learned_mask, prov = load_pruning_mask()
    random_mask = make_random_matched_mask(d=prov.d, k=prov.k, seed=20261219)
    mask = learned_mask if args.arm in {"B", "C"} else (random_mask if args.arm == "E" else None)
    base_infuse = args.arm in {"C", "D", "E"}
    remove_musical_tokens = args.arm in {"C", "D", "E"}

    backbone = load_qwen(
        QWEN_PATH,
        revision="c202236235762e1c871ad0ccb60c8ee5ba337b9a",
        dtype="bfloat16",
        device_map="cuda:0",
        local_files_only=True,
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

    donor_map = {}
    if args.control == "donor":
        by_dur = defaultdict(list)
        for r in rows:
            by_dur[round(float(r.get("crop_duration_s", r["duration_s"])), 2)].append(r)
        for d, group in by_dur.items():
            recs = list(dict.fromkeys(r["recording_id"] for r in group))
            rec_to_row = {r["recording_id"]: r for r in group}
            for i, rec in enumerate(recs):
                donor_map[rec] = rec_to_row[recs[(i + len(recs) // 2) % len(recs)] if len(recs) > 1 else rec]

    args.out_file.parent.mkdir(parents=True, exist_ok=True)
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    torch_rng = torch.Generator(device=device).manual_seed(20261219)
    t_start = time.perf_counter()

    with args.out_file.open("w") as out_f:
        for idx, row in enumerate(rows):
            if row.get("corpus", "").lower() in SEALED_CORPORA:
                raise RuntimeError("refusing sealed GTZAN row")
            if row.get("split") != "development":
                raise RuntimeError("refusing non-development row")

            dur_s = float(row.get("crop_duration_s", row["duration_s"]))
            task = str(row.get("task", "beat_list"))
            question = str(row.get("question") or row.get("instruction") or question_for(task))
            max_toks = max(args.max_new_tokens, 1200) if (dur_s >= 20.0 and task in {"beat_list", "downbeat_list", "joint_list"}) else args.max_new_tokens

            src_row = donor_map[row["recording_id"]] if args.control == "donor" else row
            features = load_feature_cache(src_row["feature_cache"], device=device)

            t_e2e_0 = time.perf_counter()
            with torch.inference_mode():
                fl, ft, al, at = model.adapter_inputs(features)
                perm = None
                if args.control == "shuffled":
                    perm = torch.randperm(fl.shape[0], generator=torch_rng, device=device)
                elif args.control == "wrong_positions":
                    shift = max(1, fl.shape[0] // 2)
                    perm = torch.roll(torch.arange(fl.shape[0], device=device), shifts=shift)

                musical = build_fused_musical_sequence(
                    fl, ft, al, at,
                    backbone.tokenizer, backbone.embedding_layer, anchor_config,
                    mask=mask, norm_policy="match",
                    infuse_music=(base_infuse and args.control != "zero_infusion"),
                    remove_musical_tokens=remove_musical_tokens,
                    residual_scale=args.residual_scale,
                    shuffle_frames_perm=perm,
                    zero_timestamp_component=(args.control == "no_timestamp"),
                )
                q_ids = backbone.chat_ids([{"role": "user", "content": question}], enable_thinking=False, add_generation_prompt=True)
                inputs_embeds = compose_question_embeddings(musical, q_ids, backbone.embedding_layer)
                attn_mask = torch.ones(inputs_embeds.shape[:2], dtype=torch.long, device=device)

                prefill_s = None
                if args.measure_prefill:
                    if torch.cuda.is_available():
                        torch.cuda.synchronize()
                    tp0 = time.perf_counter()
                    _ = backbone.model(inputs_embeds=inputs_embeds, attention_mask=attn_mask, use_cache=True)
                    if torch.cuda.is_available():
                        torch.cuda.synchronize()
                    prefill_s = time.perf_counter() - tp0

                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                tg0 = time.perf_counter()
                gen = qwen_generate(
                    backbone, inputs_embeds, attention_mask=attn_mask,
                    max_new_tokens=max_toks, do_sample=False,
                )
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                gen_s = time.perf_counter() - tg0
            e2e_s = time.perf_counter() - t_e2e_0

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
                "input_tokens": int(inputs_embeds.shape[1]),
                "generation_tokens": int(gen["generated_tokens"]),
                "prefill_s": prefill_s,
                "gen_s": gen_s,
                "latency_s": e2e_s,
            }

            if task in {"beat_list", "downbeat_list", "joint_list"}:
                target_beats = [int(x) for x in row["target_frames"]]
                target_downbeats = [int(x) for x in row["target_downbeat_frames"]] if row.get("target_downbeat_frames") is not None else None
                if task == "joint_list":
                    parsed = parse_joint_events(gen["text"], duration_s=dur_s, frame_rate_hz=50.0, eos=gen["eos"])
                    pred_b, pred_d = list(parsed.recoverable_beats), list(parsed.recoverable_downbeats)
                else:
                    parsed = parse_timestamp_list(gen["text"], duration_s=dur_s, frame_rate_hz=50.0, eos=gen["eos"])
                    pred_b = list(parsed.recoverable_frames) if task == "beat_list" else []
                    pred_d = list(parsed.recoverable_frames) if task == "downbeat_list" else []
                rec["strict_valid"] = bool(parsed.strict_valid)
                rec["scores"] = {}
                if task in {"beat_list", "joint_list"}:
                    rec["scores"]["beat"] = {str(ms): s.__dict__ for ms, s in event_metrics(target_beats, pred_b, frame_rate_hz=50.0).items()}
                if task in {"downbeat_list", "joint_list"} and target_downbeats is not None:
                    rec["scores"]["downbeat"] = {str(ms): s.__dict__ for ms, s in event_metrics(target_downbeats, pred_d, frame_rate_hz=50.0).items()}
            elif task in {"first_after", "last_before", "next_downbeat", "previous_downbeat", "nearest_downbeat"}:
                expected = str(row["target_response"]).strip()
                exp_valid, exp_none, exp_val = parse_single_timestamp(expected)
                pred_valid, pred_none, pred_val = parse_single_timestamp(gen["text"])
                rec["expected_answer"] = expected
                rec["strict_valid"] = bool(gen["eos"] and pred_valid)
                rec["exact_match"] = (
                    (gen["text"].strip().casefold() == expected.casefold())
                    or (exp_none and pred_none)
                    or (exp_val is not None and pred_val is not None and abs(pred_val - exp_val) < 1e-6)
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
            if (idx + 1) % 100 == 0 or (idx + 1) == len(rows):
                print(f"[{args.arm}|{args.panel}|{args.control}] {idx+1}/{len(rows)} elapsed={time.perf_counter()-t_start:.1f}s", flush=True)

    peak_gib = torch.cuda.max_memory_allocated() / (1024 ** 3) if torch.cuda.is_available() else 0.0
    print(f"[{args.arm}|{args.panel}|{args.control}] FINISHED {len(rows)} rows in {time.perf_counter()-t_start:.1f}s, peak={peak_gib:.2f} GiB", flush=True)


if __name__ == "__main__":
    main()
