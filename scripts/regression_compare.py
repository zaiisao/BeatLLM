#!/usr/bin/env python3
"""Bounded old/new GPU regression on identical saved crops.

Loads the historical implementation dynamically (read-only), then compares its
adapter tokens and assembled Qwen input with BeatLLM using identical cached
features, checkpoint, prompts, targets, and the same frozen Qwen instance.
This is intentionally explicit and requires artifact paths as arguments.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import torch

from beatllm.adapters.multistream import FullResolutionRhythmAdapter
from beatllm.backbones.qwen import QwenBackbone, load_qwen
from beatllm.data.features import load_legacy_explicit_anchor_cache
from beatllm.encoders.base import FeatureStream, MusicalFeatures
from beatllm.evaluation.metrics import event_metrics
from beatllm.evaluation.parsing import parse_timestamp_list
from beatllm.model import BeatLLM
from beatllm.representations.temporal import AnchorConfig


def load_json(path):
    value = json.loads(Path(path).read_text())
    if isinstance(value, dict):
        for key in ("actual", "raw", "predictions", "examples"):
            if isinstance(value.get(key), list):
                return value[key]
    if isinstance(value, list):
        return value
    raise ValueError(f"no prediction rows in {path}")


def legacy_cache_path(cache_root: Path, recording_id: str, start_frame: int) -> Path:
    key = hashlib.sha256(f"{recording_id}:{start_frame}".encode()).hexdigest()[:24]
    path = cache_root / f"{key}.npz"
    if not path.is_file():
        raise FileNotFoundError(path)
    return path


def old_musical_inputs(features, adapter, backbone, anchor_config):
    """Mirror the historical (t, timestamp/latent/auxiliary) stable ordering."""
    frame, frame_t, auxiliary, auxiliary_t, _, _ = adapter_inputs(features, adapter)
    emb = backbone.embedding_layer
    items = []
    for j in range(round(anchor_config.frame_rate_hz * anchor_config.excerpt_seconds)):
        t = j / anchor_config.frame_rate_hz
        ids = backbone.tokenizer(f"{t:.{anchor_config.timestamp_decimals}f}:",
                                 add_special_tokens=False)["input_ids"]
        items.append((t, 0, "text", ids))
        items.append((t, 1, "latent", j))
    n_frame = frame.shape[1]
    for j, t in enumerate(auxiliary_t[0].tolist()):
        items.append((float(t), 2, "latent", n_frame + j))
    all_latents = torch.cat((frame, auxiliary), dim=1)[0]
    seq = []
    for _, _, kind, value in sorted(items, key=lambda x: (x[0], x[1])):
        if kind == "text":
            ids = torch.tensor(value, device=all_latents.device)
            seq.append(emb(ids).to(all_latents.dtype))
        else:
            seq.append(all_latents[value:value + 1])
    musical = torch.cat(seq).unsqueeze(0)
    return musical.to(dtype=backbone.embedding_layer.weight.dtype)


def adapter_inputs(features, adapter):
    streams = [features.streams[name] for name in ("transformer", "grid", "subgrid")]
    values, times = [], []
    for stream in streams:
        mask = stream.valid[0] if stream.valid is not None else torch.ones(
            stream.values.shape[1], dtype=torch.bool, device=stream.values.device)
        values.append(stream.values[:, mask].float())
        t = stream.times_s if stream.times_s.ndim == 2 else stream.times_s[None]
        times.append(t[:, mask].float())
    latents, coords, _ = adapter(*values, *times,
                                 subgrid_mask=torch.ones_like(times[2], dtype=torch.bool))
    nf = values[0].shape[1]
    return latents[:, :nf], times[0], latents[:, nf:], coords[:, nf:], None, None


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--historical-root", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--qwen", required=True, help="local HF snapshot or model ID")
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--predictions", type=Path, required=True,
                   help="fixed fold-0 170-record prediction JSON; supplies crop offsets/targets")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--limit", type=int, default=8,
                   help="bounded records; use 170 for the full fixed panel")
    p.add_argument("--device-map", default="auto")
    p.add_argument("--dtype", default="bfloat16")
    p.add_argument("--max-new-tokens", type=int, default=256)
    args = p.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("GPU regression requested but CUDA is unavailable")
    rows = load_json(args.predictions)[:args.limit]
    if not rows:
        raise ValueError("empty regression panel")
    torch.manual_seed(0)
    backbone = load_qwen(args.qwen, dtype=args.dtype, device_map=args.device_map,
                         local_files_only=Path(args.qwen).exists())
    device = backbone.embedding_layer.weight.device
    hidden = int(backbone.model.config.text_config.hidden_size)
    historical = args.historical_root / "scripts/train_explicit_anchor_full_fold0.py"
    spec = importlib.util.spec_from_file_location("historical_train", historical)
    old = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(args.historical_root))
    spec.loader.exec_module(old)
    # Instantiate the adapter class from the historical V2 source, not a second
    # copy of the new class, so this comparison detects implementation drift.
    old_adapter = old.FullResolutionRhythmAdapter(1024, 101, 536, hidden).to(device)
    new_adapter = FullResolutionRhythmAdapter(1024, 101, 536, hidden).to(device)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    state = checkpoint.get("adapter", checkpoint.get("adapter_state_dict", checkpoint))
    old_adapter.load_state_dict(state, strict=True)
    new_adapter.load_state_dict(state, strict=True)
    old_adapter.eval(); new_adapter.eval()
    model = BeatLLM(new_adapter, backbone, AnchorConfig())
    # Never invoke historical main() or write to its workspace.
    old.CACHE = args.cache
    old.DEVICE = device
    records = []
    tol_rows = {20: [], 50: [], 70: []}
    old_tol_rows = {20: [], 50: [], 70: []}
    new_strict_rows = {20: [], 50: [], 70: []}
    old_strict_rows = {20: [], 50: [], 70: []}
    for row in rows:
        rid = str(row["recording_id"])
        start = int(row["start_frame"])
        path = legacy_cache_path(args.cache, rid, start)
        features = load_legacy_explicit_anchor_cache(path, duration_s=5.0,
                    feature_version="v2", context_scope="crop_local",
                    recording_id=rid, device=device)
        with torch.inference_mode():
            feat = old.load_features({"recording_id": rid}, {"start_frame": start})
            old_values = [feat[k].unsqueeze(0).float() for k in ("transformer", "grid", "subgrid")]
            old_times = [feat[k].unsqueeze(0).float() for k in
                         ("transformer_times", "grid_times", "subgrid_times")]
            for stream_index in (1, 2):
                keep = ((old_times[stream_index][0] >= 0) & (old_times[stream_index][0] < 5))
                old_values[stream_index] = old_values[stream_index][:, keep]
                old_times[stream_index] = old_times[stream_index][:, keep]
            old_latents, old_coords, _ = old_adapter(*old_values, *old_times)
            # Compare adapter states/outputs, then compare complete embedding sequence.
            new_latents, new_coords, _ = new_adapter(
                *[features.streams[n].values.float() for n in ("transformer", "grid", "subgrid")],
                *[features.streams[n].times_s.unsqueeze(0).float() if features.streams[n].times_s.ndim == 1
                  else features.streams[n].times_s.float() for n in ("transformer", "grid", "subgrid")])
            old_latents = old_latents
            adapter_max = float((old_latents - new_latents).abs().max().cpu())
            old_full, old_attention, old_musical_count = old.prompt_for(
                backbone.tokenizer, backbone.model, old_adapter,
                {"recording_id": rid}, {"start_frame": start})
            old_musical = old_full[:, :old_musical_count]
            new_prompt = model.build_input(features,
                "Return every beat time in this five-second excerpt as an ascending comma-separated list of seconds with two decimal places. Return only the list.")
            qlen = new_prompt.question_token_count
            new_musical = new_prompt.inputs_embeds[:, :-qlen]
            input_max = float((old_musical - new_musical).abs().max().cpu())
            targets = [int(x) for x in row["target_frames"]]
            target_ids, _ = old.target_ids(backbone.tokenizer, targets)
            full_ids = backbone.chat_ids([{"role":"user","content":"Return every beat time in this five-second excerpt as an ascending comma-separated list of seconds with two decimal places. Return only the list."}], add_generation_prompt=True).to(device)
            old_input = old_full
            old_att = old_attention
            old_train = backbone.model(inputs_embeds=torch.cat((old_input, backbone.embedding_layer(target_ids)), 1),
                                      attention_mask=torch.ones((1, old_input.shape[1]+target_ids.shape[1]), dtype=torch.long, device=device), return_dict=True)
            old_logits = old_train.logits[:, old_input.shape[1]-1:old_input.shape[1]-1+target_ids.shape[1]]
            new_out = model(features, "Return every beat time in this five-second excerpt as an ascending comma-separated list of seconds with two decimal places. Return only the list.", target_ids, return_logits=True)
            logits_max = float((old_logits - new_out["logits"]).abs().max().cpu())
            old_gen = backbone.model.generate(inputs_embeds=old_input, attention_mask=old_att,
                max_new_tokens=args.max_new_tokens, eos_token_id=backbone.eos_token_id,
                pad_token_id=backbone.tokenizer.pad_token_id, do_sample=False)
            old_ids = old_gen[0, -args.max_new_tokens:].tolist()
            old_content = old_ids[:old_ids.index(backbone.eos_token_id)] if backbone.eos_token_id in old_ids else old_ids
            old_text = backbone.tokenizer.decode(old_content, skip_special_tokens=True).strip()
            old_eos = backbone.eos_token_id in old_ids
            new_gen = model.generate(features,
                "Return every beat time in this five-second excerpt as an ascending comma-separated list of seconds with two decimal places.",
                max_new_tokens=args.max_new_tokens)
            new_content = list(new_gen["raw_token_ids"])
            if backbone.eos_token_id in new_content:
                new_content = new_content[:new_content.index(backbone.eos_token_id)]
            old_emitted = (old_content[-len(new_content):] if new_content else [])
            pred = parse_timestamp_list(new_gen["raw_text"], duration_s=5,
                                        eos=new_gen["eos"], frame_rate_hz=50)
            old_pred = parse_timestamp_list(old_text, duration_s=5,
                                            eos=old_eos, frame_rate_hz=50)
            for tol, metric in event_metrics(targets, pred.recoverable_frames).items():
                tol_rows[tol].append(metric.f1)
            for tol, metric in event_metrics(targets, old_pred.recoverable_frames).items():
                old_tol_rows[tol].append(metric.f1)
            for tol, metric in event_metrics(targets,
                    pred.recoverable_frames if pred.strict_valid else ()).items():
                new_strict_rows[tol].append(metric.f1)
            for tol, metric in event_metrics(targets,
                    old_pred.recoverable_frames if old_pred.strict_valid else ()).items():
                old_strict_rows[tol].append(metric.f1)
            records.append({"recording_id":rid,"start_frame":start,
                "adapter_output_max_abs":adapter_max,"interleaved_input_max_abs":input_max,
                "teacher_forced_logits_max_abs":logits_max,
                "old_generated_text":old_text,"new_generated_text":new_gen["raw_text"],
                "generated_token_ids_equal":old_emitted == new_content,
                "generated_text_equal":old_text == new_gen["text"],
                "target_frames":targets,"new_parsed_frames":pred.recoverable_frames,
                "old_parsed_frames":old_pred.recoverable_frames,
                "old_strict_valid":old_pred.strict_valid,"old_eos":old_eos,
                "new_strict_valid":pred.strict_valid,"new_eos":new_gen["eos"],
                "old_exact_list":list(old_pred.recoverable_frames)==targets,
                "new_exact_list":list(pred.recoverable_frames)==targets,
                "old_exact_count":len(old_pred.recoverable_frames)==len(targets),
                "new_exact_count":len(pred.recoverable_frames)==len(targets)})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({"mode":"inference-only","n":len(records),
        "checkpoint":str(args.checkpoint),"qwen":args.qwen,"records":records,
        "old_recoverable_macro_f1":{"20":float(np.mean(old_tol_rows[20])),"50":float(np.mean(old_tol_rows[50])),"70":float(np.mean(old_tol_rows[70]))},
        "new_recoverable_macro_f1":{"20":float(np.mean(tol_rows[20])),"50":float(np.mean(tol_rows[50])),"70":float(np.mean(tol_rows[70]))},
        "old_strict_macro_f1":{"20":float(np.mean(old_strict_rows[20])),"50":float(np.mean(old_strict_rows[50])),"70":float(np.mean(old_strict_rows[70]))},
        "new_strict_macro_f1":{"20":float(np.mean(new_strict_rows[20])),"50":float(np.mean(new_strict_rows[50])),"70":float(np.mean(new_strict_rows[70]))},
        "old_exact_list_accuracy":float(np.mean([r["old_exact_list"] for r in records])),
        "new_exact_list_accuracy":float(np.mean([r["new_exact_list"] for r in records])),
        "old_exact_count_accuracy":float(np.mean([r["old_exact_count"] for r in records])),
        "new_exact_count_accuracy":float(np.mean([r["new_exact_count"] for r in records])),
        "old_eos_rate":float(np.mean([r["old_eos"] for r in records])),
        "new_eos_rate":float(np.mean([r["new_eos"] for r in records]))},indent=2)+"\n")
    print(json.dumps({"output":str(args.output),"n":len(records),
        "max_adapter_abs":max(r["adapter_output_max_abs"] for r in records),
        "max_input_abs":max(r["interleaved_input_max_abs"] for r in records),
        "max_logits_abs":max(r["teacher_forced_logits_max_abs"] for r in records),
        "generated_equal":sum(r["generated_token_ids_equal"] for r in records),
        "old_recoverable_f1_50":float(np.mean(old_tol_rows[50])),
        "new_recoverable_f1_50":float(np.mean(tol_rows[50]))},indent=2))


if __name__ == "__main__":
    main()
