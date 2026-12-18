#!/usr/bin/env python3
"""Evaluate E8: Local O2-250 continuous embeddings with original timestamp anchors."""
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
from beatllm.model import BeatLLM
from beatllm.representations.temporal import (
    AnchorConfig,
    _stable_temporal_concat,
    compose_question_embeddings,
    timestamp_token_ids,
)
from beatllm.training import load_checkpoint

SEALED_CORPORA = {"gtzan"}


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
            streams,
            info["frame_rate_hz"],
            info["duration_s"],
            info["excerpt_start_s"],
            info["schema_version"],
            info["encoder"],
            info["encoder_revision"],
            {**info.get("metadata", {}), "source_hash": info.get("source_hash")},
        )
    features.validate()
    return features

O2_250_CKPT = Path(
    "/disk3/jaehoon/BeatLLM-migration/length-agnostic-temporal-grounding/"
    "research/continuation_optimizer_audit/runs/O2/step-000250.pt"
)
QWEN_PATH = (
    "/disk3/hf_cache/mir_llm_embedding_poc_v2/hub/models--Qwen--Qwen3.5-9B/"
    "snapshots/c202236235762e1c871ad0ccb60c8ee5ba337b9a"
)
REL_MANIFEST = Path("experiments/qc_retrieval/manifests/eval_relational.jsonl")
OUT_DIR = Path("experiments/matched_evidence_audit")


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


def build_window_musical_embeds(
    frame_latents: torch.Tensor,
    frame_times: torch.Tensor,
    auxiliary_latents: torch.Tensor,
    auxiliary_times: torch.Tensor,
    dur_s: float,
    lo: float,
    hi: float,
    tokenizer,
    embed_tokens,
    anchor_config: AnchorConfig,
) -> torch.Tensor:
    device = frame_latents.device
    frame_count = int(frame_latents.shape[0])
    frame_indices = [
        f for f in range(frame_count)
        if (lo - 1e-6) <= (f / anchor_config.frame_rate_hz) <= (hi + 1e-6)
    ]
    if not frame_indices:
        # Fallback to nearest frame if window is empty (should not happen for valid crops)
        nearest_f = min(range(frame_count), key=lambda f: abs(f / anchor_config.frame_rate_hz - 0.5 * (lo + hi)))
        frame_indices = [nearest_f]

    groups = [timestamp_token_ids(tokenizer, f, anchor_config) for f in frame_indices]
    token_ids = [tid for g in groups for tid in g]
    token_tensor = torch.tensor(token_ids, dtype=torch.long, device=device)
    anchor_embeddings = embed_tokens(token_tensor)
    anchor_frame_rep = torch.repeat_interleave(
        torch.tensor(frame_indices, dtype=torch.long, device=device),
        torch.tensor([len(g) for g in groups], dtype=torch.long, device=device),
    )
    anchor_times = anchor_frame_rep.to(torch.float64) / anchor_config.frame_rate_hz

    frame_idx_t = torch.tensor(frame_indices, dtype=torch.long, device=device)
    sel_frame_latents = frame_latents.index_select(0, frame_idx_t)
    sel_frame_times = frame_idx_t.to(torch.float64) / anchor_config.frame_rate_hz

    aux_t64 = auxiliary_times.to(torch.float64)
    aux_mask = (
        (aux_t64 >= -1e-6)
        & (aux_t64 < dur_s - 1e-9)
        & (aux_t64 >= lo - 1e-6)
        & (aux_t64 <= hi + 1e-6)
    )
    sel_aux_latents = auxiliary_latents[aux_mask]
    sel_aux_times = auxiliary_times[aux_mask]

    return _stable_temporal_concat(
        [anchor_embeddings, sel_frame_latents, sel_aux_latents],
        [anchor_times, sel_frame_times, sel_aux_times],
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--window-s", type=float, required=True, help="Half-window in seconds (1, 2, or 4)")
    parser.add_argument("--out-file", type=Path, default=None)
    args = parser.parse_args()

    out_file = args.out_file or (OUT_DIR / f"E8_w{int(args.window_s)}.jsonl")
    out_file.parent.mkdir(parents=True, exist_ok=True)

    rows = read_jsonl(REL_MANIFEST)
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
    load_checkpoint(O2_250_CKPT, adapter=adapter, mode="weights_only", strict=True, map_location=device)
    adapter.eval()

    anchor_config = AnchorConfig(frame_rate_hz=50.0, decimals=2, coordinate_version="v2_crop_relative")
    model = BeatLLM(
        adapter,
        backbone,
        anchor_config,
        temporal_mode="explicit_anchor",
        anchor_embedding_mode="native",
    )

    # Precompute adapter outputs once per unique crop (120 crops)
    crop_cache: dict[tuple[str, int, float], tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = {}
    t_start = time.perf_counter()
    results = []

    with out_file.open("w") as f:
        for idx, row in enumerate(rows):
            if row.get("corpus", "").lower() in SEALED_CORPORA:
                raise RuntimeError("refusing sealed GTZAN row")
            if row.get("split") != "development":
                raise RuntimeError("refusing non-development row")

            dur_s = float(row.get("crop_duration_s", row["duration_s"]))
            key = (row["recording_id"], int(row["start_frame"]), round(dur_s, 2))
            if key not in crop_cache:
                features = load_feature_cache(row["feature_cache"], device=device)
                with torch.inference_mode():
                    frame_lat, frame_t, aux_lat, aux_t = model.adapter_inputs(features)
                crop_cache[key] = (
                    frame_lat.cpu(), frame_t.cpu(), aux_lat.cpu(), aux_t.cpu(),
                )

            frame_lat, frame_t, aux_lat, aux_t = (t.to(device) for t in crop_cache[key])
            t_ref = float(row["reference_time_s"])
            question = str(row["question"])
            lo = max(0.0, t_ref - args.window_s)
            hi = min(dur_s, t_ref + args.window_s)

            t0 = time.perf_counter()
            with torch.inference_mode():
                musical = build_window_musical_embeds(
                    frame_lat, frame_t, aux_lat, aux_t,
                    dur_s, lo, hi,
                    backbone.tokenizer, backbone.embedding_layer, anchor_config,
                )
                question_ids = backbone.chat_ids(
                    [{"role": "user", "content": question}],
                    enable_thinking=False, add_generation_prompt=True,
                )
                inputs_embeds = compose_question_embeddings(
                    musical, question_ids, backbone.embedding_layer,
                )
                attn_mask = torch.ones(inputs_embeds.shape[:2], dtype=torch.long, device=device)
                gen = qwen_generate(
                    backbone, inputs_embeds, attention_mask=attn_mask,
                    max_new_tokens=512, do_sample=False,
                )
            lat_s = time.perf_counter() - t0

            expected = str(row["target_response"]).strip()
            exp_valid, exp_none, exp_val = parse_single_timestamp(expected)
            pred_valid, pred_none, pred_val = parse_single_timestamp(gen["text"])
            target_in_window = True if exp_none else (exp_val is not None and lo - 1e-6 <= exp_val <= hi + 1e-6)
            exact = (
                (gen["text"].strip().casefold() == expected.casefold())
                or (exp_none and pred_none)
                or (exp_val is not None and pred_val is not None and abs(pred_val - exp_val) < 1e-6)
            )
            if exp_none:
                w50 = bool(pred_none)
                mae = None
            else:
                w50 = bool(pred_val is not None and exp_val is not None and abs(pred_val - exp_val) <= 0.050 + 1e-6)
                mae = (abs(pred_val - exp_val) * 1000.0) if (pred_val is not None and exp_val is not None) else None

            rec = {
                "condition": f"E8_w{int(args.window_s)}",
                "window_s": args.window_s,
                "target_in_window": target_in_window,
                "recording_id": row["recording_id"],
                "corpus": row["corpus"],
                "duration_s": dur_s,
                "task": row["task"],
                "held_out_formulation": bool(row.get("held_out_formulation", False)),
                "reference_time_s": t_ref,
                "question": question,
                "expected_answer": expected,
                "response": gen["text"],
                "raw_response": gen["raw_text"],
                "eos": bool(gen["eos"]),
                "truncated": bool(gen["truncated"]),
                "input_tokens": int(inputs_embeds.shape[1]),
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
            if (idx + 1) % 150 == 0 or (idx + 1) == len(rows):
                print(
                    f"[E8_w{int(args.window_s)}] {idx+1}/{len(rows)} "
                    f"w50={np.mean([x['within_50ms'] for x in results]):.4f} "
                    f"elapsed={time.perf_counter()-t_start:.1f}s",
                    flush=True,
                )


if __name__ == "__main__":
    main()
