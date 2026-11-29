#!/usr/bin/env python3
"""Config-driven shared training loop for precomputed crop feature manifests."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import time

import torch

from _common import load_features_for_row, load_yaml, row_question, row_target, target_token_ids, write_jsonl
from musicllm.adapters.multistream import FullResolutionRhythmAdapter
from musicllm.backbones.qwen import load_qwen
from musicllm.data.datasets import SEALED_CORPORA, read_jsonl
from musicllm.data.sampling import ManifestExampleSampler
from musicllm.evaluation.runner import evaluate_rows, summarize_rows
from musicllm.model import MusicLLM
from musicllm.representations.temporal import AnchorConfig
from musicllm.representations.semantic import (NumericProbabilityProjection,
                                                beat_downbeat_probabilities,
                                                SemanticTokenIds)
from musicllm.training.checkpoint import checkpoint_step, load_checkpoint, save_checkpoint
from musicllm.training.trainer import OptimizationConfig, build_cosine_scheduler


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    cfg = load_yaml(args.config)
    torch.manual_seed(int(cfg.get("training", {}).get("seed", 271127)))
    manifest = Path(cfg["data"]["train_manifest"]).expanduser()
    rows = read_jsonl(manifest)
    if any(row.get("split") != "train" for row in rows):
        raise RuntimeError("training manifest must contain training split rows only")
    if any(row.get("corpus", "").lower() in SEALED_CORPORA for row in rows):
        raise RuntimeError("training manifest references sealed GTZAN")
    model_cfg = cfg["model"]
    backbone = load_qwen(model_cfg["backbone"], model_cfg.get("backbone_revision"),
                         model_cfg.get("dtype", "bfloat16"), model_cfg.get("device_map", "auto"),
                         local_files_only=bool(model_cfg.get("local_files_only", False)))
    device = backbone.embedding_layer.weight.device
    adapter_cfg = cfg.get("adapter", {})
    adapter = FullResolutionRhythmAdapter(
        int(adapter_cfg.get("transformer_dim", 1024)), int(adapter_cfg.get("grid_dim", 101)),
        int(adapter_cfg.get("subgrid_dim", 536)), int(backbone.model.config.text_config.hidden_size),
        int(adapter_cfg.get("width", 256)), int(adapter_cfg.get("heads", 8)),
        int(adapter_cfg.get("layers", 2))).to(device)
    anchor_cfg = cfg.get("representation", {})
    anchor = AnchorConfig(float(anchor_cfg.get("frame_rate_hz", 50)),
                          float(anchor_cfg.get("excerpt_seconds", 5)),
                          int(anchor_cfg.get("timestamp_decimals", 2)),
                          anchor_cfg.get("coordinate_version", "v2_crop_relative"))
    semantic_mode = anchor_cfg.get("semantic", "none")
    projection = NumericProbabilityProjection(int(backbone.model.config.text_config.hidden_size),
                                              device=device, dtype=torch.float32) if semantic_mode == "numeric" else None
    if semantic_mode == "numeric":
        seed_features = load_features_for_row(rows[0], cfg["data"].get("cache_root"), device)
        probs = beat_downbeat_probabilities(seed_features.streams["subgrid"].values[0, :, :280].float())
        probs = probs[:min(256, len(probs))]
        ids = torch.tensor([SemanticTokenIds().rest, SemanticTokenIds().beat,
                            SemanticTokenIds().one], device=device)
        representatives = backbone.embedding_layer(ids).detach()
        projection.initialize_scale_matched(probs, representatives)
    model = MusicLLM(adapter, backbone, anchor, semantic_mode=semantic_mode,
                     semantic_projection=projection)
    training = cfg["training"]
    accumulation = int(training.get("gradient_accumulation", 1))
    opt_cfg = OptimizationConfig(float(training.get("learning_rate", 1e-4)),
                                 float(training.get("weight_decay", .01)),
                                 int(training.get("warmup_updates", 30)),
                                 int(training["total_updates"]),
                                 float(training.get("gradient_clip", 1.0)),
                                 accumulation)
    optimizer = torch.optim.AdamW(model.trainable_parameters(), lr=opt_cfg.learning_rate,
                                  weight_decay=opt_cfg.weight_decay)
    scheduler = build_cosine_scheduler(optimizer, opt_cfg)
    sampler = ManifestExampleSampler(rows, int(training.get("seed", 271127)),
                                     training.get("corpus_weights", {}),
                                     training.get("task_weights", {}))
    start_step = 0
    resume = training.get("resume_checkpoint")
    resume_info = None
    resume_mode = training.get("resume_mode", "exact")
    if resume_mode not in {"exact", "fresh_schedule"}:
        raise ValueError("resume_mode must be exact or fresh_schedule")
    if resume:
        saved_preview = torch.load(resume, map_location="cpu", weights_only=False)
        saved_cfg = saved_preview.get("config") or {}
        if resume_mode == "exact" and saved_cfg:
            for section, fields in (("model", ("backbone", "backbone_revision")),
                                    ("adapter", ("transformer_dim", "grid_dim", "subgrid_dim", "width", "heads", "layers")),
                                    ("representation", ("temporal", "semantic", "frame_rate_hz", "excerpt_seconds", "coordinate_version")),
                                    ("training", ("learning_rate", "weight_decay", "warmup_updates", "total_updates"))):
                old = saved_cfg.get(section, {})
                new = cfg.get(section, {})
                changed = [field for field in fields if field in old and old.get(field) != new.get(field)]
                if changed:
                    raise ValueError(f"exact resume configuration differs in {section}: {changed}; use fresh_schedule explicitly")
        resume_info = load_checkpoint(resume, adapter=adapter, optimizer=optimizer,
                                      scheduler=scheduler if resume_mode == "exact" else None,
                                      sampler=sampler,
                                      allow_model_only=bool(training.get("allow_model_only_resume", False)),
                                      extra_modules={"projection": projection} if projection is not None else None)
        if resume_mode == "fresh_schedule":
            for group in optimizer.param_groups:
                group["lr"] = opt_cfg.learning_rate
                group["initial_lr"] = opt_cfg.learning_rate
            scheduler = build_cosine_scheduler(optimizer, opt_cfg)
        start_step = checkpoint_step(resume_info)
        if start_step > int(training["total_updates"]):
            raise ValueError("resume checkpoint is beyond requested cumulative update budget")
    out = Path(cfg["paths"]["output_dir"]).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    log_path = out / "training.jsonl"
    logs = []
    save_every = int(training.get("checkpoint_every", 250))
    validate_every = int(training.get("validate_every", 0))
    dev_rows = []
    if cfg["data"].get("development_manifest"):
        dev_rows = read_jsonl(Path(cfg["data"]["development_manifest"]).expanduser())
        if any(row.get("split") != "development" for row in dev_rows):
            raise RuntimeError("validation manifest must contain development split rows only")
        if any(row.get("corpus", "").lower() in SEALED_CORPORA for row in dev_rows):
            raise RuntimeError("validation manifest references sealed GTZAN")
    cache_root = cfg["data"].get("cache_root")
    best_score = float("-inf")
    update_start_time = time.monotonic()
    if dev_rows and bool(training.get("evaluate_at_initialization", False)) and start_step == 0:
        model.eval()
        initial_rows = evaluate_rows(model, dev_rows, cache_root=cache_root,
                                     max_new_tokens=int(cfg.get("evaluation", {}).get("max_new_tokens", 256)))
        initial_summary = summarize_rows(initial_rows)
        write_jsonl(out / "validation-000000.jsonl", initial_rows)
        (out / "validation-000000.summary.json").write_text(json.dumps(initial_summary, indent=2) + "\n")
        initial_task_scores = []
        for task_rows in initial_summary.get("by_task", {}).values():
            event_scores = [task_rows[event]["50"]["f1"]
                            for event in ("beat", "downbeat") if event in task_rows]
            if event_scores:
                initial_task_scores.append(sum(event_scores) / len(event_scores))
        if initial_task_scores:
            best_score = sum(initial_task_scores) / len(initial_task_scores)
            save_checkpoint(out / "best.pt", adapter=adapter, step=0,
                            optimizer=optimizer, scheduler=scheduler, sampler=sampler,
                            config=cfg, metadata={"selection_metric": "mean available event F50",
                                                  "selection_score": best_score},
                            extra_modules={"projection": projection} if projection is not None else None)
        model.train()
    for step in range(start_step + 1, int(training["total_updates"]) + 1):
        batch_rows = [sampler.sample() for _ in range(int(training.get("batch_size", 1)) * accumulation)]
        items = []
        for row in batch_rows:
            features = load_features_for_row(row, cache_root, device)
            events_target = row_target(row, anchor.frame_rate_hz, anchor.decimals)
            ids = target_token_ids(backbone.tokenizer, events_target, device)
            items.append((features, row_question(row), ids))
        # Existing experiments use one example per optimizer update. For a
        # larger batch, average losses and gradients with explicit accumulation.
        model.train()
        backbone.model.eval()
        optimizer.zero_grad(set_to_none=True)
        losses, task_losses, tokens = [], Counter(), 0
        for sample_row, (features, question, ids) in zip(batch_rows, items):
            result = model(features, question, ids)
            loss = result["loss"] / len(items)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"non-finite loss at update {step}")
            loss.backward()
            loss_value = float(result["loss"].detach())
            losses.append(loss_value)
            task_losses[sample_row.get("task", "beat_list")] += loss_value / len(items)
            tokens += int(ids.numel())
        grad_norm = torch.nn.utils.clip_grad_norm_(model.trainable_parameters(), opt_cfg.gradient_clip)
        optimizer.step()
        scheduler.step()
        row = {"step": step, "loss": sum(losses) / len(losses),
               "loss_by_task": dict(task_losses),
               "gradient_norm": float(grad_norm), "target_tokens": tokens,
               "lr": scheduler.get_last_lr()[0],
               "seen_recordings": len(sampler.seen_recordings),
               "seen_crops": len(sampler.seen_crops),
               "corpus_exposure": dict(Counter(r["corpus"] for r in batch_rows)),
               "task_exposure": dict(Counter(r.get("task", "beat_list") for r in batch_rows)),
               "elapsed_s": time.monotonic() - update_start_time,
               "updates_per_s": step / max(1e-6, time.monotonic() - update_start_time),
               "gpu_peak_memory_gib": (torch.cuda.max_memory_allocated(device) / 2**30
                                        if device.type == "cuda" else None)}
        logs.append(row)
        validation_due = bool(dev_rows and validate_every and
                              (step % validate_every == 0 or step == int(training["total_updates"])))
        if validation_due:
            model.eval()
            val_rows = evaluate_rows(model, dev_rows, cache_root=cache_root,
                                     max_new_tokens=int(cfg.get("evaluation", {}).get("max_new_tokens", 256)))
            val_summary = summarize_rows(val_rows)
            write_jsonl(out / f"validation-{step:06d}.jsonl", val_rows)
            (out / f"validation-{step:06d}.summary.json").write_text(json.dumps(val_summary, indent=2) + "\n")
            task_f1 = []
            for task_rows in val_summary.get("by_task", {}).values():
                event_scores = [task_rows[event]["50"]["f1"]
                                for event in ("beat", "downbeat") if event in task_rows]
                if event_scores:
                    task_f1.append(sum(event_scores) / len(event_scores))
            score = sum(task_f1) / len(task_f1) if task_f1 else float("nan")
            row["validation_equal_task_F50"] = score
            row["validation_summary"] = str(out / f"validation-{step:06d}.summary.json")
            if score > best_score:
                best_score = score
                save_checkpoint(out / "best.pt", adapter=adapter, step=step,
                                optimizer=optimizer, scheduler=scheduler, sampler=sampler,
                                config=cfg, metadata={"selection_metric": "mean available event F50",
                                                      "selection_score": score},
                                extra_modules={"projection": projection} if projection is not None else None)
            model.train()
        if step % save_every == 0 or validation_due or step == int(training["total_updates"]):
            digest = save_checkpoint(out / f"step-{step:06d}.pt", adapter=adapter, step=step,
                                     optimizer=optimizer, scheduler=scheduler, sampler=sampler,
                                     config=cfg, metadata={"resume_source": str(resume) if resume else None},
                                     extra_modules={"projection": projection} if projection is not None else None)
            row["checkpoint_sha256"] = digest
            save_checkpoint(out / "latest.pt", adapter=adapter, step=step,
                            optimizer=optimizer, scheduler=scheduler, sampler=sampler,
                            config=cfg, metadata={"resume_source": str(resume) if resume else None},
                            extra_modules={"projection": projection} if projection is not None else None)
            write_jsonl(log_path, logs)
        if step % int(training.get("log_every", 10)) == 0 or step == start_step + 1:
            print(json.dumps(row), flush=True)
    print(json.dumps({"complete": True, "updates": int(training["total_updates"]),
                      "output_dir": str(out), "resume_state_available": resume_info is not None}))


if __name__ == "__main__":
    main()

