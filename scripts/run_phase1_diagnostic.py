#!/usr/bin/env python3
"""Phase I: Frozen-checkpoint interference diagnostic for masked timestamp latent infusion."""
from __future__ import annotations

import json
from pathlib import Path
import random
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
from beatllm.representations.infusion import (
    apply_timestamp_mask,
    build_fused_musical_sequence,
    calibrate_residual_to_rms,
    load_pruning_mask,
    make_random_matched_mask,
)
from beatllm.representations.temporal import AnchorConfig, compose_question_embeddings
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
DEV_10S = Path("/disk3/jaehoon/BeatLLM-migration/artifacts/long_context_official/development_10s.jsonl")
REL_MANIFEST = Path("experiments/qc_retrieval/manifests/eval_relational.jsonl")
OUT_DIR = Path("experiments/timestamp_latent_infusion/phase1")

RMS_RATIOS = [0.01, 0.05, 0.10, 0.25, 0.50, 1.00]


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


def build_timestamp_probes(seed: int = 20261219) -> list[dict]:
    """Build 60 timestamp-only numerical grounding probes (scalar, point, compare, list) with unseen values."""
    rng = random.Random(seed)
    probes = []
    # Unseen timestamps in [0.00, 39.98] (including >30s extrapolation and odd frames)
    pool = [i for i in range(5, 1995) if i % 7 in {1, 3, 5}]

    # 1. Scalar (20): return the marked timestamp
    for idx in range(20):
        t_idx = rng.choice(pool)
        t_str = f"{t_idx / 50.0:.2f}"
        probes.append({
            "task": "scalar",
            "lines": [(t_str, "TARGET")],
            "question": "What is the time of TARGET in seconds? Output only the number, with two decimal places.",
            "expected": t_str,
        })
    # 2. Point (15): find TARGET among 12 timestamps
    for idx in range(15):
        chosen = sorted(rng.sample(pool, 12))
        target_i = rng.randrange(12)
        lines = [(f"{c / 50.0:.2f}", "TARGET" if j == target_i else "ITEM") for j, c in enumerate(chosen)]
        probes.append({
            "task": "point",
            "lines": lines,
            "question": "Find TARGET and give its time in seconds, to two decimal places. Return only the number.",
            "expected": f"{chosen[target_i] / 50.0:.2f}",
        })
    # 3. Adjacent compare (15): A vs B separated by 20ms (1 frame)
    for idx in range(15):
        t_idx = rng.choice(pool[:-2])
        a_first = rng.random() < 0.5
        t_a, t_b = (t_idx, t_idx + 1) if a_first else (t_idx + 1, t_idx)
        lines = [(f"{t_a / 50.0:.2f}", "A"), (f"{t_b / 50.0:.2f}", "B")]
        rng.shuffle(lines)
        probes.append({
            "task": "compare",
            "lines": lines,
            "question": "Which marked timestamp is earlier, A or B? Output only A or B.",
            "expected": "A" if a_first else "B",
        })
    # 4. List (10): 3-4 BEATs among 12 timestamps
    for idx in range(10):
        chosen = sorted(rng.sample(pool, 12))
        beat_idx = set(rng.sample(range(12), 4))
        lines = [(f"{c / 50.0:.2f}", "BEAT" if j in beat_idx else "REST") for j, c in enumerate(chosen)]
        expected = [f"{chosen[j] / 50.0:.2f}" for j in sorted(beat_idx)]
        probes.append({
            "task": "list",
            "lines": lines,
            "question": "List every time marked BEAT, in increasing order, as a JSON array of decimal seconds. Ignore REST. Output only the array.",
            "expected": json.dumps(expected),
        })
    return probes


def eval_timestamp_probe_condition(
    probes: list[dict],
    backbone,
    mask: torch.Tensor | None,
    *,
    noise_std_ratio: float | None = None,
    rng_seed: int = 20261219,
) -> dict:
    device = backbone.embedding_layer.weight.device
    torch_rng = torch.Generator(device=device).manual_seed(rng_seed)
    correct_by_task = {"scalar": [], "point": [], "compare": [], "list": []}
    for p in probes:
        # Build sequence: each line is "<ts>: <label>\n", where <ts>: has mask/noise applied
        parts_embeds = []
        for ts_str, label in p["lines"]:
            ts_ids = backbone.tokenizer(f"{ts_str}:", add_special_tokens=False)["input_ids"]
            lbl_ids = backbone.tokenizer(f" {label}\n", add_special_tokens=False)["input_ids"]
            ts_emb = backbone.embedding_layer(torch.tensor(ts_ids, dtype=torch.long, device=device))
            if mask is not None:
                ts_emb = apply_timestamp_mask(ts_emb, mask, norm_policy="match")
            if noise_std_ratio is not None and noise_std_ratio > 0.0:
                noise = torch.randn(ts_emb.shape, generator=torch_rng, device=device, dtype=torch.float32)
                ts_emb = ts_emb + calibrate_residual_to_rms(noise, ts_emb, mask, noise_std_ratio)
            lbl_emb = backbone.embedding_layer(torch.tensor(lbl_ids, dtype=torch.long, device=device))
            parts_embeds.extend([ts_emb, lbl_emb])
        q_ids = backbone.chat_ids([{"role": "user", "content": p["question"]}], enable_thinking=False, add_generation_prompt=True)
        # Wrap sequence inside user turn before question
        prefix_ids = backbone.tokenizer("<|im_start|>user\n", add_special_tokens=False)["input_ids"]
        nl_ids = backbone.tokenizer("\n", add_special_tokens=False)["input_ids"]
        suffix_text = backbone.tokenizer.apply_chat_template(
            [{"role": "user", "content": p["question"]}], tokenize=False, add_generation_prompt=True, enable_thinking=False,
        ).split("<|im_start|>user\n", 1)[1]
        suffix_ids = backbone.tokenizer(suffix_text, add_special_tokens=False)["input_ids"]
        seq = torch.cat([
            backbone.embedding_layer(torch.tensor(prefix_ids, dtype=torch.long, device=device)),
            *parts_embeds,
            backbone.embedding_layer(torch.tensor(nl_ids, dtype=torch.long, device=device)),
            backbone.embedding_layer(torch.tensor(suffix_ids, dtype=torch.long, device=device)),
        ], dim=0).unsqueeze(0)
        attn = torch.ones(seq.shape[:2], dtype=torch.long, device=device)
        with torch.inference_mode():
            gen = qwen_generate(backbone, seq, attention_mask=attn, max_new_tokens=64, do_sample=False)
        resp = gen["text"].strip()
        if p["task"] in {"scalar", "point"}:
            ok = resp == p["expected"]
        elif p["task"] == "compare":
            ok = resp.upper()[:1] == p["expected"]
        else:
            try:
                pred_arr = json.loads(resp)
                exp_arr = json.loads(p["expected"])
                ok = [f"{float(x):.2f}" for x in pred_arr] == [f"{float(x):.2f}" for x in exp_arr]
            except Exception:
                ok = resp.replace(" ", "") == p["expected"].replace(" ", "")
        correct_by_task[p["task"]].append(float(ok))
    all_scores = [v for vals in correct_by_task.values() for v in vals]
    return {
        "overall": float(np.mean(all_scores)),
        **{k: float(np.mean(v)) for k, v in correct_by_task.items()},
    }


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    learned_mask, prov = load_pruning_mask()
    random_mask = make_random_matched_mask(d=prov.d, k=prov.k, seed=20261219)
    (OUT_DIR / "mask_provenance.json").write_text(json.dumps({
        "learned": prov.__dict__,
        "random_seed": 20261219,
        "random_k": int(random_mask.sum().item()),
    }, indent=2))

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

    # 1. Timestamp-only numerical grounding probes
    print("Running Phase I timestamp-only probes...", flush=True)
    probes = build_timestamp_probes()
    probe_results = {
        "original": eval_timestamp_probe_condition(probes, backbone, None),
        "learned_masked": eval_timestamp_probe_condition(probes, backbone, learned_mask),
        "random_masked": eval_timestamp_probe_condition(probes, backbone, random_mask),
    }
    for r in RMS_RATIOS:
        probe_results[f"learned_noise_{r:.2f}"] = eval_timestamp_probe_condition(probes, backbone, learned_mask, noise_std_ratio=r)
        probe_results[f"random_noise_{r:.2f}"] = eval_timestamp_probe_condition(probes, backbone, random_mask, noise_std_ratio=r)
    for k, v in probe_results.items():
        print(f"  [Probe] {k:20s}: overall={v['overall']:.3f} scalar={v['scalar']:.3f} point={v['point']:.3f} cmp={v['compare']:.3f} list={v['list']:.3f}", flush=True)

    # 2. Rhythmic QA subset (6 joint_list 5s rows + 10 relational rows for fast sweep)
    joint_rows = [r for r in read_jsonl(DEV_5S) if r["task"] == "joint_list"][:6]
    rel_rows = read_jsonl(REL_MANIFEST)[:10]
    qa_rows = joint_rows + rel_rows

    # Precompute adapter features + natural RMS stats
    crop_feats = {}
    rms_ratios_natural = []
    for r in qa_rows:
        key = (r["recording_id"], int(r["start_frame"]), round(float(r["duration_s"]), 2))
        if key not in crop_feats:
            feats = load_feature_cache(r["feature_cache"], device=device)
            with torch.inference_mode():
                fl, ft, al, at = model.adapter_inputs(feats)
            crop_feats[key] = (fl, ft, al, at)
            ts_emb = backbone.embedding_layer(torch.tensor(backbone.tokenizer("1.00:", add_special_tokens=False)["input_ids"], device=device))
            ts_rms = ts_emb.float().pow(2).mean().sqrt().item()
            fl_rms = fl.float().pow(2).mean().sqrt().item()
            rms_ratios_natural.append(fl_rms / max(ts_rms, 1e-8))
    print(f"Natural O2-250 frame_latent / timestamp_emb RMS ratio: mean={np.mean(rms_ratios_natural):.3f}", flush=True)

    def eval_qa_condition(name: str, mask: torch.Tensor | None, mode: str, rms_ratio: float | None = None) -> dict:
        torch_rng = torch.Generator(device=device).manual_seed(20261219)
        beat_f50s, db_f50s, rel_w50s = [], [], []
        for idx, r in enumerate(qa_rows):
            key = (r["recording_id"], int(r["start_frame"]), round(float(r["duration_s"]), 2))
            fl, ft, al, at = crop_feats[key]
            perm = torch.randperm(fl.shape[0], generator=torch_rng, device=device) if mode == "shuffled" else None
            noise = None
            if mode == "noise":
                # Count timestamp tokens
                from beatllm.representations.infusion import timestamp_tokens_and_frame_map
                ae, _, _ = timestamp_tokens_and_frame_map(fl.shape[0], backbone.tokenizer, backbone.embedding_layer, anchor_config, device)
                noise = torch.randn(ae.shape, generator=torch_rng, device=device, dtype=torch.float32)
            with torch.inference_mode():
                musical = build_fused_musical_sequence(
                    fl, ft, al, at, backbone.tokenizer, backbone.embedding_layer, anchor_config,
                    mask=mask, norm_policy="match",
                    infuse_music=(mode in {"noise", "music", "shuffled"}),
                    remove_musical_tokens=False,
                    target_rms_ratio=rms_ratio,
                    noise_residual=noise,
                    shuffle_frames_perm=perm,
                )
                q = str(r.get("question") or "List every beat and downbeat in this excerpt with its timestamp and type (B or DB).")
                q_ids = backbone.chat_ids([{"role": "user", "content": q}], enable_thinking=False, add_generation_prompt=True)
                inp = compose_question_embeddings(musical, q_ids, backbone.embedding_layer)
                attn = torch.ones(inp.shape[:2], dtype=torch.long, device=device)
                gen = qwen_generate(backbone, inp, attention_mask=attn, max_new_tokens=512, do_sample=False)
            if r["task"] == "joint_list":
                parsed = parse_joint_events(gen["text"], duration_s=float(r["duration_s"]), frame_rate_hz=50.0, eos=gen["eos"])
                tb = [int(x) for x in r["target_frames"]]
                td = [int(x) for x in r["target_downbeat_frames"]]
                beat_f50s.append(event_metrics(tb, list(parsed.recoverable_beats), frame_rate_hz=50.0)[50].f1)
                db_f50s.append(event_metrics(td, list(parsed.recoverable_downbeats), frame_rate_hz=50.0)[50].f1)
            else:
                _, exp_none, exp_val = parse_single_timestamp(r["target_response"])
                _, pred_none, pred_val = parse_single_timestamp(gen["text"])
                w50 = bool(pred_none) if exp_none else bool(pred_val is not None and exp_val is not None and abs(pred_val - exp_val) <= 0.050 + 1e-6)
                rel_w50s.append(float(w50))
        res = {
            "beat_f50": float(np.mean(beat_f50s)),
            "downbeat_f50": float(np.mean(db_f50s)),
            "rel_w50": float(np.mean(rel_w50s)),
        }
        print(f"  [QA] {name:24s}: beat_f50={res['beat_f50']:.3f} db_f50={res['downbeat_f50']:.3f} rel_w50={res['rel_w50']:.3f}", flush=True)
        return res

    print("Running Phase I rhythmic QA diagnostic...", flush=True)
    qa_results = {
        "original": eval_qa_condition("original", None, "none"),
        "learned_masked": eval_qa_condition("learned_masked", learned_mask, "none"),
        "random_masked": eval_qa_condition("random_masked", random_mask, "none"),
    }
    for r in RMS_RATIOS:
        qa_results[f"learned_noise_{r:.2f}"] = eval_qa_condition(f"learned_noise_{r:.2f}", learned_mask, "noise", r)
        qa_results[f"learned_music_{r:.2f}"] = eval_qa_condition(f"learned_music_{r:.2f}", learned_mask, "music", r)
        qa_results[f"learned_shuffled_{r:.2f}"] = eval_qa_condition(f"learned_shuffled_{r:.2f}", learned_mask, "shuffled", r)
        qa_results[f"random_noise_{r:.2f}"] = eval_qa_condition(f"random_noise_{r:.2f}", random_mask, "noise", r)
        qa_results[f"random_music_{r:.2f}"] = eval_qa_condition(f"random_music_{r:.2f}", random_mask, "music", r)

    # 3. Early Qwen hidden-state drift inspection on 4 crops (layer 0 and layer 1)
    print("Inspecting early Qwen hidden-state drift...", flush=True)
    drift_results = {}
    sample_rows = joint_rows[:4]
    for cond_name, m_arg, mode_arg, r_arg in [
        ("learned_masked", learned_mask, "none", None),
        ("learned_music_0.05", learned_mask, "music", 0.05),
        ("learned_music_0.10", learned_mask, "music", 0.10),
        ("learned_music_0.25", learned_mask, "music", 0.25),
        ("learned_music_0.50", learned_mask, "music", 0.50),
        ("random_music_0.10", random_mask, "music", 0.10),
        ("random_music_0.25", random_mask, "music", 0.25),
    ]:
        cos_l0, cos_l1, rel_l0, rel_l1 = [], [], [], []
        for sr in sample_rows:
            key = (sr["recording_id"], int(sr["start_frame"]), round(float(sr["duration_s"]), 2))
            fl, ft, al, at = crop_feats[key]
            q_ids = backbone.chat_ids([{"role": "user", "content": sr["question"]}], enable_thinking=False, add_generation_prompt=True)
            with torch.inference_mode():
                m_orig = build_fused_musical_sequence(fl, ft, al, at, backbone.tokenizer, backbone.embedding_layer, anchor_config)
                inp_orig = compose_question_embeddings(m_orig, q_ids, backbone.embedding_layer)
                out_orig = backbone.model(inputs_embeds=inp_orig, output_hidden_states=True, use_cache=False)

                m_pert = build_fused_musical_sequence(
                    fl, ft, al, at, backbone.tokenizer, backbone.embedding_layer, anchor_config,
                    mask=m_arg, norm_policy="match", infuse_music=(mode_arg != "none"), target_rms_ratio=r_arg,
                )
                inp_pert = compose_question_embeddings(m_pert, q_ids, backbone.embedding_layer)
                out_pert = backbone.model(inputs_embeds=inp_pert, output_hidden_states=True, use_cache=False)

            for layer_idx, (c_list, r_list) in [(1, (cos_l0, rel_l0)), (2, (cos_l1, rel_l1))]:
                h0 = out_orig.hidden_states[layer_idx][0].float()
                h1 = out_pert.hidden_states[layer_idx][0].float()
                c_list.append(torch.nn.functional.cosine_similarity(h0, h1, dim=-1).mean().item())
                r_list.append(((h1 - h0).norm(dim=-1) / h0.norm(dim=-1).clamp_min(1e-8)).mean().item())
        drift_results[cond_name] = {
            "layer0_cos": float(np.mean(cos_l0)), "layer0_rel_l2": float(np.mean(rel_l0)),
            "layer1_cos": float(np.mean(cos_l1)), "layer1_rel_l2": float(np.mean(rel_l1)),
        }

    summary = {
        "natural_frame_latent_to_ts_rms_ratio": float(np.mean(rms_ratios_natural)),
        "timestamp_probes": probe_results,
        "rhythmic_qa": qa_results,
        "hidden_state_drift": drift_results,
    }
    (OUT_DIR / "phase1_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"Saved Phase I summary to {OUT_DIR / 'phase1_summary.json'}", flush=True)


if __name__ == "__main__":
    main()
