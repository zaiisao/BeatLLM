#!/usr/bin/env python3
"""Matched frozen-Qwen adapter training for Beat This! representations A/B."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from beatllm.adapters.beat_this import BeatThisRhythmAdapter
from beatllm.backbones.qwen import load_qwen
from beatllm.encoders.base import FeatureStream, MusicalFeatures
from beatllm.model import BeatLLM
from beatllm.representations.temporal import AnchorConfig
from beatllm.tasks import row_question, row_target

QWEN = "/disk3/hf_cache/mir_llm_embedding_poc_v2/hub/models--Qwen--Qwen3.5-9B/snapshots/c202236235762e1c871ad0ccb60c8ee5ba337b9a"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_features(row: dict, device: torch.device) -> MusicalFeatures:
    with np.load(row["beat_this_feature_cache"], allow_pickle=False) as f:
        hidden = np.array(f["hidden"], copy=True)
        logits = np.array(f["logits"], copy=True)
        times = np.array(f["times_s"], copy=True)
    offset = round(float(row.get("window_start_s", 0.0)) * 50)
    count = round(float(row["duration_s"]) * 50)
    if hidden.shape[0] < offset + count or logits.shape != (hidden.shape[0], 2):
        raise ValueError(f"cached parent features do not cover local window for {row['example_id']}")
    hidden = torch.as_tensor(hidden[offset:offset + count], device=device, dtype=torch.float32)[None]
    logits = torch.as_tensor(logits[offset:offset + count], device=device, dtype=torch.float32)[None]
    local_times = torch.as_tensor(times[offset:offset + count] - offset / 50.0,
                                  device=device, dtype=torch.float32)
    valid = torch.ones((1, count), device=device, dtype=torch.bool)
    streams = {
        "beat_this_hidden": FeatureStream(hidden, local_times, valid, "beat_this_hidden"),
        "beat_this_logits": FeatureStream(logits, local_times, valid, "beat_this_logits"),
    }
    return MusicalFeatures(streams, 50.0, count / 50.0, encoder="Beat This!",
                           metadata={"recording_id": row["recording_id"]})


def response_loss(model: BeatLLM, backbone, features: MusicalFeatures,
                  question: str, target_ids: torch.Tensor):
    for module in backbone.model.modules():
        if "rope_deltas" in module.__dict__:
            module.__dict__["rope_deltas"] = None
    prompt = model.build_input(features, question)
    target = backbone.embedding_layer(target_ids)
    seq = torch.cat((prompt.inputs_embeds, target), dim=1)
    mask = torch.cat((prompt.attention_mask, torch.ones_like(target_ids)), dim=1)
    output = backbone.model(inputs_embeds=seq, attention_mask=mask,
                            return_dict=True, use_cache=False,
                            logits_to_keep=target_ids.shape[1] + 1)
    logits = output.logits[:, :-1, :]
    loss = F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]),
                           target_ids.to(logits.device).reshape(-1))
    return loss, prompt


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--arm", choices=("A", "B"), required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--steps", type=int, default=3000)
    p.add_argument("--resume", action="store_true")
    a = p.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required; refusing CPU fallback")
    manifest_hash = sha256(a.manifest)
    rows = [json.loads(line) for line in a.manifest.read_text().splitlines() if line.strip()]
    if len(rows) != 3000 or any(r.get("split") != "train" or r.get("corpus", "").lower() == "gtzan" for r in rows):
        raise RuntimeError("expected exactly 3000 non-GTZAN training rows")
    if any("beat_this_feature_cache" not in r for r in rows):
        raise RuntimeError("manifest must come from scripts/extract_beat_this_features.py")

    a.output.mkdir(parents=True, exist_ok=True)
    log = a.output / "training.jsonl"
    resume_path = a.output / "resume.pt"
    backbone = load_qwen(QWEN, dtype="bfloat16", device_map={"": 0}, local_files_only=True)
    backbone.freeze()
    device = backbone.embedding_layer.weight.device
    # Match the concurrent training script: seed adapter initialization after
    # loading the frozen language model so model construction cannot shift it.
    seed_all(20261223)
    llm_dim = int(backbone.embedding_layer.weight.shape[1])
    adapter = BeatThisRhythmAdapter(include_logits=a.arm == "B", llm_dim=llm_dim).to(device)
    model = BeatLLM(adapter, backbone, AnchorConfig(frame_rate_hz=50.0),
                    temporal_mode="explicit_anchor", question_conditioned=False)
    if any(parameter.requires_grad for parameter in backbone.model.parameters()):
        raise RuntimeError("Qwen parameters must stay frozen")
    backbone.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    backbone.model.train()
    for module in backbone.model.modules():
        if isinstance(module, torch.nn.Dropout):
            module.eval()
    backbone.model.config.use_cache = False
    adapter.train()

    optimizer = torch.optim.AdamW(adapter.parameters(), lr=2e-5, weight_decay=0.01)
    def lr_schedule(step):
        if step < 75:
            return (step + 1) / 75
        return 0.5 * (1 + math.cos(math.pi * (step - 75) / max(1, a.steps - 75)))
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_schedule)
    start = 0
    if a.resume:
        ckpt = torch.load(resume_path, map_location="cpu", weights_only=False)
        if ckpt["manifest_sha256"] != manifest_hash or ckpt["steps"] != a.steps or ckpt["arm"] != a.arm:
            raise RuntimeError("resume checkpoint configuration/hash mismatch")
        adapter.load_state_dict(ckpt["adapter"])
        optimizer.load_state_dict(ckpt["optimizer"])
        scheduler.load_state_dict(ckpt["scheduler"])
        start = int(ckpt["step"])
        torch.set_rng_state(ckpt["rng"])
        torch.cuda.set_rng_state_all(ckpt["cuda_rng"])
    elif resume_path.exists():
        raise FileExistsError("existing run; pass --resume")
    elif log.exists():
        log.rename(log.with_name(f"training_uncheckpointed_{int(time.time())}.jsonl"))

    for gpu in range(torch.cuda.device_count()):
        torch.cuda.reset_peak_memory_stats(gpu)
    with log.open("a" if start else "w") as stream:
        for i in range(start, a.steps):
            row = rows[i]
            features = load_features(row, device)
            question = row_question(row)
            response = row_target(row)
            ids = backbone.tokenizer(response, add_special_tokens=False)["input_ids"] + [backbone.eos_token_id]
            target_ids = torch.tensor([ids], device=device, dtype=torch.long)
            optimizer.zero_grad(set_to_none=True)
            t0 = time.perf_counter()
            loss, prompt = response_loss(model, backbone, features, question, target_ids)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"nonfinite loss at update {i + 1}")
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(adapter.parameters(), 1.0)
            if not torch.isfinite(norm):
                raise FloatingPointError(f"nonfinite gradient at update {i + 1}")
            optimizer.step()
            scheduler.step()
            torch.cuda.synchronize(device)
            record = {"step": i + 1, "arm": a.arm, "loss": float(loss.detach()),
                      "grad_norm": float(norm), "seconds": time.perf_counter() - t0,
                      "example_id": row["example_id"], "recording_id": row["recording_id"],
                      "task": row["task"], "prompt_tokens": prompt.inputs_embeds.shape[1],
                      "target_tokens": len(ids),
                      "peak_gib": [torch.cuda.max_memory_allocated(g) / 2**30
                                   for g in range(torch.cuda.device_count())]}
            stream.write(json.dumps(record) + "\n")
            stream.flush()
            del features, target_ids, prompt, loss
            if (i + 1) % 250 == 0 or i + 1 == a.steps:
                payload = {"arm": a.arm, "step": i + 1, "steps": a.steps,
                           "manifest_sha256": manifest_hash,
                           "adapter": adapter.state_dict()}
                final = a.output / f"step-{i + 1:06d}.pt"
                tmp = final.with_suffix(".pt.tmp")
                torch.save(payload, tmp)
                os.replace(tmp, final)
                payload.update(optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict(),
                               rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state_all())
                tmp = a.output / "resume.pt.tmp"
                torch.save(payload, tmp)
                os.replace(tmp, resume_path)
                print(json.dumps({"checkpoint": str(final), "sha256": sha256(final)}), flush=True)

    print(json.dumps({"complete": True, "arm": a.arm, "steps": a.steps,
                      "manifest_sha256": manifest_hash,
                      "trainable_parameters": sum(p.numel() for p in adapter.parameters()),
                      "device": str(device)}))


if __name__ == "__main__":
    main()
