#!/usr/bin/env python3
"""Run stream-specific causal interventions and musical embedding scale sweep on frozen O2-250."""
from __future__ import annotations

import csv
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
from beatllm.evaluation.parsing import parse_joint_events
from beatllm.model import BeatLLM
from beatllm.representations.temporal import AnchorConfig, compose_question_embeddings, interleave_explicit_anchors
from beatllm.training import load_checkpoint

O2_250_CKPT = Path(
    "/disk3/jaehoon/BeatLLM-migration/length-agnostic-temporal-grounding/"
    "research/continuation_optimizer_audit/runs/O2/step-000250.pt"
)
QWEN_PATH = (
    "/disk3/hf_cache/mir_llm_embedding_poc_v2/hub/models--Qwen--Qwen3.5-9B/"
    "snapshots/c202236235762e1c871ad0ccb60c8ee5ba337b9a"
)
DEV_5S = Path("/disk3/jaehoon/BeatLLM-migration/artifacts/long_context_official/development_5s.jsonl")
REL_MANIFEST = Path("experiments/qc_retrieval/manifests/eval_relational.jsonl")
OUT_DIR = Path("experiments/representation_comprehension_audit")

SCALE_MULTIPLIERS = [0.0, 0.01, 0.03, 0.1, 0.3, 0.5, 1.0, 2.0, 3.0]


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


def parse_single_timestamp(text: str) -> tuple[bool, bool, float | None]:
    cleaned = re.sub(r"\s+", " ", str(text).strip()).rstrip(" .,:;\n")
    if cleaned.upper() == "NONE":
        return True, True, None
    m = re.search(r"(-?\d+(?:\.\d+)?)", cleaned)
    if not m:
        return False, False, None
    val = float(m.group(1))
    return (np.isfinite(val), False, val) if np.isfinite(val) else (False, False, None)


def apply_stream_intervention(
    features: MusicalFeatures,
    donor: MusicalFeatures,
    intervention: str,
    seed: int = 20261219,
) -> MusicalFeatures:
    rng = torch.Generator(device=features.streams["transformer"].values.device).manual_seed(seed)
    new_streams = {}
    for name in ("transformer", "grid", "subgrid"):
        st = features.streams[name]
        v = st.values.clone()
        short = {"transformer": "T", "grid": "G", "subgrid": "S"}[name]
        if intervention == f"zero_{short}" or (intervention.startswith("solo_") and intervention != f"solo_{short}"):
            v = torch.zeros_like(v)
        elif intervention.startswith("pair_") and short not in intervention[5:]:
            v = torch.zeros_like(v)
        elif intervention == f"mean_{short}":
            v = v.mean(dim=1, keepdim=True).expand_as(v).clone()
        elif intervention == f"donor_{short}":
            dv = donor.streams[name].values
            if dv.shape[1] >= v.shape[1]:
                v = dv[:, :v.shape[1]].clone()
            else:
                v = torch.nn.functional.pad(dv, (0, 0, 0, v.shape[1] - dv.shape[1]))
        elif intervention == f"shuffle_{short}":
            perm = torch.randperm(v.shape[1], generator=rng, device=v.device)
            v = v.index_select(1, perm)
        elif intervention == "shift_all_0.5s":
            # Circularly shift by +0.50s (25 frames at 50Hz, 5 at 10Hz)
            shift = 25 if name in {"transformer", "subgrid"} else 5
            v = torch.roll(v, shifts=shift, dims=1)
        new_streams[name] = FeatureStream(v, st.times_s, st.valid, st.name, st.metadata)
    return MusicalFeatures(
        new_streams, features.frame_rate_hz, features.duration_s,
        features.excerpt_start_s, features.schema_version,
        features.encoder, features.encoder_revision, features.metadata,
    )


def main():
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    dev5 = read_jsonl(DEV_5S)
    joint_rows = [r for r in dev5 if r["task"] == "joint_list"][:10]
    rel_rows = [r for r in read_jsonl(REL_MANIFEST) if float(r["duration_s"]) <= 10.1][:15]
    donor_row = [r for r in dev5 if r["task"] == "joint_list"][15]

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
    load_checkpoint(O2_250_CKPT, adapter=adapter, mode="weights_only", strict=True, map_location=device)
    adapter.eval()

    anchor_config = AnchorConfig(frame_rate_hz=50.0, decimals=2, coordinate_version="v2_crop_relative")
    model = BeatLLM(adapter, backbone, anchor_config, temporal_mode="explicit_anchor", anchor_embedding_mode="native")
    donor_feat = load_feature_cache(donor_row["feature_cache"], device=device)

    def eval_config(scale: float = 1.0, intervention: str = "full") -> dict:
        beat_f50s, db_f50s, shift_f50s, rel_w50s, valids = [], [], [], [], []
        for r in joint_rows:
            feat = load_feature_cache(r["feature_cache"], device=device)
            if intervention != "full":
                feat = apply_stream_intervention(feat, donor_feat, intervention)
            with torch.inference_mode():
                fl, ft, al, at = model.adapter_inputs(feat)
                fl = fl * scale
                al = al * scale
                musical = interleave_explicit_anchors(fl, ft, al, at, backbone.tokenizer, backbone.embedding_layer, anchor_config)
                q_ids = backbone.chat_ids([{"role": "user", "content": r["question"]}], enable_thinking=False, add_generation_prompt=True)
                inp = compose_question_embeddings(musical, q_ids, backbone.embedding_layer)
                attn = torch.ones(inp.shape[:2], dtype=torch.long, device=device)
                gen = qwen_generate(backbone, inp, attention_mask=attn, max_new_tokens=256, do_sample=False)
            pj = parse_joint_events(gen["text"], duration_s=float(r["duration_s"]), frame_rate_hz=50.0, eos=gen["eos"])
            tb = [int(x) for x in r["target_frames"]]
            td = [int(x) for x in r["target_downbeat_frames"]]
            beat_f50s.append(event_metrics(tb, list(pj.recoverable_beats), frame_rate_hz=50.0)[50].f1)
            db_f50s.append(event_metrics(td, list(pj.recoverable_downbeats), frame_rate_hz=50.0)[50].f1)
            valids.append(float(pj.strict_valid))
            if intervention == "shift_all_0.5s":
                tb_shifted = [(x + 25) % int(float(r["duration_s"]) * 50) for x in tb]
                shift_f50s.append(event_metrics(tb_shifted, list(pj.recoverable_beats), frame_rate_hz=50.0)[50].f1)

        for r in rel_rows:
            feat = load_feature_cache(r["feature_cache"], device=device)
            if intervention != "full":
                feat = apply_stream_intervention(feat, donor_feat, intervention)
            with torch.inference_mode():
                fl, ft, al, at = model.adapter_inputs(feat)
                fl = fl * scale
                al = al * scale
                musical = interleave_explicit_anchors(fl, ft, al, at, backbone.tokenizer, backbone.embedding_layer, anchor_config)
                q_ids = backbone.chat_ids([{"role": "user", "content": r["question"]}], enable_thinking=False, add_generation_prompt=True)
                inp = compose_question_embeddings(musical, q_ids, backbone.embedding_layer)
                attn = torch.ones(inp.shape[:2], dtype=torch.long, device=device)
                gen = qwen_generate(backbone, inp, attention_mask=attn, max_new_tokens=64, do_sample=False)
            _, exp_none, exp_val = parse_single_timestamp(r["target_response"])
            _, pred_none, pred_val = parse_single_timestamp(gen["text"])
            w50 = bool(pred_none) if exp_none else bool(pred_val is not None and exp_val is not None and abs(pred_val - exp_val) <= 0.050 + 1e-6)
            rel_w50s.append(float(w50))

        return {
            "beat_f50": round(float(np.mean(beat_f50s)), 4),
            "db_f50": round(float(np.mean(db_f50s)), 4),
            "shifted_beat_f50": round(float(np.mean(shift_f50s)), 4) if shift_f50s else None,
            "rel_w50": round(float(np.mean(rel_w50s)), 4),
            "strict_valid": round(float(np.mean(valids)), 4),
        }

    # 1. Scale sweep
    print("Running musical embedding scale sweep...", flush=True)
    scale_rows = []
    for s in SCALE_MULTIPLIERS:
        res = eval_config(scale=s, intervention="full")
        row = {"scale": s, **res}
        scale_rows.append(row)
        print(f"  scale={s:<5g}: beat={res['beat_f50']:.3f} db={res['db_f50']:.3f} rel={res['rel_w50']:.3f} valid={res['strict_valid']:.3f}", flush=True)
    with (OUT_DIR / "scale_sweep_results.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(scale_rows[0].keys()))
        w.writeheader()
        w.writerows(scale_rows)

    # 2. Stream causal interventions
    print("Running stream causal interventions...", flush=True)
    interventions = [
        "full",
        "zero_T", "zero_G", "zero_S",
        "mean_T", "mean_G", "mean_S",
        "donor_T", "donor_G", "donor_S",
        "shuffle_T", "shuffle_G", "shuffle_S",
        "shift_all_0.5s",
        "solo_T", "solo_G", "solo_S",
        "pair_TG", "pair_TS", "pair_GS",
    ]
    int_rows = []
    for iv in interventions:
        res = eval_config(scale=1.0, intervention=iv)
        row = {"intervention": iv, **res}
        int_rows.append(row)
        extra = f" shifted_beat={res['shifted_beat_f50']:.3f}" if res["shifted_beat_f50"] is not None else ""
        print(f"  {iv:16s}: beat={res['beat_f50']:.3f} db={res['db_f50']:.3f} rel={res['rel_w50']:.3f} valid={res['strict_valid']:.3f}{extra}", flush=True)
    with (OUT_DIR / "causal_intervention_results.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(int_rows[0].keys()))
        w.writeheader()
        w.writerows(int_rows)

    print(f"Done in {time.perf_counter()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
