#!/usr/bin/env python3
"""Evaluate numerical grounding timestamp-only probes for Phase II arms (with and without infusion)."""
from __future__ import annotations

import json
from pathlib import Path
import random

import numpy as np
import torch

from beatllm.adapters.multistream import FullResolutionRhythmAdapter
from beatllm.backbones.qwen import generate as qwen_generate, load_qwen
from beatllm.encoders.base import FeatureStream, MusicalFeatures
from beatllm.model import BeatLLM
from beatllm.representations.infusion import (
    apply_timestamp_mask,
    load_pruning_mask,
    make_random_matched_mask,
)
from beatllm.representations.temporal import AnchorConfig
from beatllm.training import load_checkpoint

QWEN_PATH = (
    "/disk3/hf_cache/mir_llm_embedding_poc_v2/hub/models--Qwen--Qwen3.5-9B/"
    "snapshots/c202236235762e1c871ad0ccb60c8ee5ba337b9a"
)
DEV_5S = Path("/disk3/jaehoon/BeatLLM-migration/artifacts/long_context_official/development_5s.jsonl")
OUT_PATH = Path("experiments/timestamp_latent_infusion/eval/timestamp_probes_phase2.json")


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


def build_probes(seed: int = 20261219) -> list[dict]:
    rng = random.Random(seed)
    probes = []
    pool = [i for i in range(5, 1995) if i % 7 in {1, 3, 5}]
    for _ in range(20):
        t_idx = rng.choice(pool)
        t_str = f"{t_idx / 50.0:.2f}"
        probes.append({
            "task": "scalar",
            "lines": [(t_str, "TARGET")],
            "question": "What is the time of TARGET in seconds? Output only the number, with two decimal places.",
            "expected": t_str,
        })
    for _ in range(15):
        chosen = sorted(rng.sample(pool, 12))
        target_i = rng.randrange(12)
        lines = [(f"{c / 50.0:.2f}", "TARGET" if j == target_i else "ITEM") for j, c in enumerate(chosen)]
        probes.append({
            "task": "point",
            "lines": lines,
            "question": "Find TARGET and give its time in seconds, to two decimal places. Return only the number.",
            "expected": f"{chosen[target_i] / 50.0:.2f}",
        })
    for _ in range(15):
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
    for _ in range(10):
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


def run_probes(probes, backbone, mask, music_latents: torch.Tensor | None, residual_scale: float) -> dict:
    device = backbone.embedding_layer.weight.device
    correct_by_task = {"scalar": [], "point": [], "compare": [], "list": []}
    for p_idx, p in enumerate(probes):
        parts_embeds = []
        for l_idx, (ts_str, label) in enumerate(p["lines"]):
            ts_ids = backbone.tokenizer(f"{ts_str}:", add_special_tokens=False)["input_ids"]
            lbl_ids = backbone.tokenizer(f" {label}\n", add_special_tokens=False)["input_ids"]
            ts_emb = backbone.embedding_layer(torch.tensor(ts_ids, dtype=torch.long, device=device))
            if mask is not None:
                ts_emb = apply_timestamp_mask(ts_emb, mask, norm_policy="match")
            if music_latents is not None:
                lat = music_latents[(p_idx * 13 + l_idx) % music_latents.shape[0]].unsqueeze(0).expand(ts_emb.shape[0], -1)
                inv_m = (1.0 - mask.to(device=device, dtype=lat.dtype)) if mask is not None else 1.0
                ts_emb = ts_emb + (lat * inv_m * residual_scale).to(ts_emb.dtype)
            lbl_emb = backbone.embedding_layer(torch.tensor(lbl_ids, dtype=torch.long, device=device))
            parts_embeds.extend([ts_emb, lbl_emb])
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
    return {"overall": float(np.mean(all_scores)), **{k: float(np.mean(v)) for k, v in correct_by_task.items()}}


def main():
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    learned_mask, prov = load_pruning_mask()
    random_mask = make_random_matched_mask(d=prov.d, k=prov.k, seed=20261219)
    probes = build_probes()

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
    anchor_config = AnchorConfig(frame_rate_hz=50.0, decimals=2, coordinate_version="v2_crop_relative")
    model = BeatLLM(adapter, backbone, anchor_config, temporal_mode="explicit_anchor", anchor_embedding_mode="native")

    sample_feat = load_feature_cache(read_jsonl(DEV_5S)[0]["feature_cache"], device=device)

    results = {}
    for arm in ["A", "B", "C", "D", "E"]:
        mask = learned_mask if arm in {"B", "C"} else (random_mask if arm == "E" else None)
        results[f"arm_{arm}_no_infusion"] = run_probes(probes, backbone, mask, None, 0.0032)
        if arm in {"C", "D", "E"}:
            ckpt = Path(f"experiments/timestamp_latent_infusion/runs/arm_{arm}/step-000250.pt")
            load_checkpoint(ckpt, adapter=adapter, mode="weights_only", strict=True, map_location=device)
            adapter.eval()
            with torch.inference_mode():
                fl, _, _, _ = model.adapter_inputs(sample_feat)
            results[f"arm_{arm}_with_infusion"] = run_probes(probes, backbone, mask, fl, 0.0032)

    OUT_PATH.write_text(json.dumps(results, indent=2))
    print(f"Saved {OUT_PATH}", flush=True)
    for k, v in results.items():
        print(f"  {k:24s}: overall={v['overall']:.3f} scalar={v['scalar']:.3f} point={v['point']:.3f} cmp={v['compare']:.3f} list={v['list']:.3f}", flush=True)


if __name__ == "__main__":
    main()
