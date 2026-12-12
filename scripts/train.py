#!/usr/bin/env python3
"""Train the selected adapter with ordinary autoregressive cross-entropy."""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import torch

from _common import load_features_for_row, load_yaml, target_token_ids
from beatllm.adapters.multistream import FullResolutionRhythmAdapter
from beatllm.backbones.qwen import load_qwen
from beatllm.data.datasets import SEALED_CORPORA, read_jsonl
from beatllm.data.sampling import ManifestExampleSampler
from beatllm.model import BeatLLM
from beatllm.representations.temporal import AnchorConfig
from beatllm.tasks import row_question, row_target
from beatllm.training import (
    build_cosine_scheduler,
    build_optimizer,
    checkpoint_step,
    expected_manifest_position,
    resolve_update_window,
    load_checkpoint,
    save_checkpoint,
    sha256_file,
)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument(
        "--mode", choices=("weights_only", "exact_resume", "phase_continuation",
                           "s1_continuation"),
        help="weights_only starts fresh; exact_resume restores all run state; "
             "phase_continuation restores optimizer/sampler/RNG with a fresh schedule; "
             "s1_continuation reproduces the historical S1 optimizer-only restoration",
    )
    parser.add_argument("--checkpoint", type=Path, help="weights or exact-resume checkpoint")
    parser.add_argument("--resume", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--init", type=Path, help=argparse.SUPPRESS)
    return parser.parse_args()


def resolve_training_mode(args, training: dict) -> tuple[str, Path | None]:
    """Map legacy flags explicitly and reject ambiguous legacy config fields."""
    checkpoint = args.checkpoint
    mode = args.mode
    if args.resume is not None:
        if checkpoint is not None or args.init is not None or mode not in {None, "exact_resume"}:
            raise ValueError("--resume cannot be combined with another checkpoint or mode")
        checkpoint, mode = args.resume, "exact_resume"
    if args.init is not None:
        if checkpoint is not None or mode not in {None, "weights_only", "s1_continuation"}:
            raise ValueError("--init cannot be combined with another checkpoint mode")
        checkpoint = args.init
        mode = mode or "weights_only"

    legacy_resume_fields = {"resume_checkpoint", "resume_mode", "restore_optimizer_state"}
    if mode is None and any(key in training for key in legacy_resume_fields):
        raise ValueError(
            "legacy resume fields are ambiguous; pass --mode exact_resume or "
            "--mode s1_continuation with --checkpoint explicitly"
        )
    mode = mode or "weights_only"
    if mode in {"exact_resume", "phase_continuation", "s1_continuation"} and checkpoint is None:
        raise ValueError(f"--mode {mode} requires --checkpoint")
    if mode == "weights_only" and checkpoint is None and args.checkpoint is not None:
        raise ValueError("weights_only mode requires a checkpoint")
    return mode, checkpoint


def main():
    args = parse_args()
    cfg = load_yaml(args.config)
    data = cfg["data"]
    training = cfg["training"]
    model_cfg = cfg["model"]
    adapter_cfg = cfg["adapter"]
    mode, checkpoint_path = resolve_training_mode(args, training)

    manifest_path = Path(data["train_manifest"]).expanduser()
    rows = read_jsonl(manifest_path)
    if any(
        str(row.get("corpus", "")).lower() in SEALED_CORPORA
        or str(row.get("split", "")).lower() != "train"
        for row in rows
    ):
        raise ValueError("training manifest must contain training rows only; GTZAN is sealed")

    seed = int(training.get("seed", 271127))
    random.seed(seed)
    torch.manual_seed(seed)
    backbone = load_qwen(
        model_cfg["backbone"], revision=model_cfg.get("backbone_revision"),
        dtype=model_cfg.get("dtype", "bfloat16"),
        device_map=model_cfg.get("device_map", "auto"),
        local_files_only=bool(model_cfg.get("local_files_only", True)),
    )
    device = backbone.embedding_layer.weight.device
    hidden_size = int(backbone.model.config.hidden_size)
    adapter = FullResolutionRhythmAdapter(llm_dim=hidden_size, **adapter_cfg).to(device)
    representation = cfg.get("representation", {})
    anchor_config = AnchorConfig(
        frame_rate_hz=float(representation.get("frame_rate_hz", 50)),
        decimals=int(representation.get("timestamp_decimals", 2)),
        coordinate_version=representation.get("coordinate_version", "v2_crop_relative"),
    )
    model = BeatLLM(
        adapter, backbone, anchor_config,
        temporal_mode=representation.get("temporal", "explicit_anchor"),
        anchor_embedding_mode=representation.get("anchor_embedding_mode", "native"),
    )
    if training.get("qwen_activation_checkpointing", False):
        if not hasattr(backbone.model, "gradient_checkpointing_enable"):
            raise RuntimeError("this Qwen Transformers model does not expose gradient checkpointing")
        backbone.model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False},
        )
        backbone.model.config.use_cache = False

    sampler = ManifestExampleSampler(
        rows, seed=seed, corpus_weights=training.get("corpus_weights", {}),
        task_weights=training.get("task_weights", {}),
    )
    total_updates = int(training["total_updates"])
    schedule_updates = int(training.get("schedule_updates", total_updates))
    learning_rate = float(training.get("learning_rate", 2e-5))
    weight_decay = float(training.get("weight_decay", 0.01))
    warmup_updates = int(training.get("warmup_updates", 75))
    gradient_clip = float(training.get("gradient_clip", 1.0))
    fixed_schedule = bool(training.get("fixed_schedule", False))
    target_only_logits = bool(training.get("target_only_logits", False))
    if schedule_updates <= 0:
        raise ValueError("schedule_updates must be positive")

    optimizer = build_optimizer(
        adapter, learning_rate=learning_rate, weight_decay=weight_decay,
    )
    scheduler = build_cosine_scheduler(
        optimizer, warmup_updates=warmup_updates, total_updates=schedule_updates,
    )
    manifest_hash = sha256_file(manifest_path)
    resume_signature = {
        "manifest_sha256": manifest_hash,
        "total_updates": total_updates,
        "schedule_updates": schedule_updates,
        "warmup_updates": warmup_updates,
        "learning_rate": learning_rate,
        "weight_decay": weight_decay,
        "gradient_clip": gradient_clip,
        "fixed_schedule": fixed_schedule,
        "target_only_logits": target_only_logits,
        "qwen_activation_checkpointing": bool(
            training.get("qwen_activation_checkpointing", False)
        ),
        "seed": seed,
        "corpus_weights": training.get("corpus_weights", {}),
        "task_weights": training.get("task_weights", {}),
        "cache_root": data.get("cache_root"),
        "backbone": model_cfg["backbone"],
        "backbone_revision": model_cfg.get("backbone_revision"),
        "adapter": adapter_cfg,
        "representation": representation,
    }
    checkpoint_update = None
    phase_update_start = 0
    phase_manifest_start = 0
    if checkpoint_path is not None:
        payload = load_checkpoint(
            checkpoint_path, adapter=adapter, mode=mode,
            optimizer=optimizer if mode != "weights_only" else None,
            scheduler=scheduler if mode == "exact_resume" else None,
            sampler=sampler if mode in {"exact_resume", "phase_continuation"} else None,
            expected_signature=resume_signature if mode == "exact_resume" else None,
            manifest_sha256=manifest_hash if mode == "exact_resume" else None,
            map_location="cpu",
        )
        if mode == "exact_resume":
            checkpoint_update = checkpoint_step(payload)
            metadata = payload["metadata"]
            phase_update_start = int(metadata.get("phase_update_start", 0))
            phase_manifest_start = int(metadata.get("phase_manifest_start", 0))
            expected_position = expected_manifest_position(metadata, checkpoint_update)
            if fixed_schedule and sampler.manifest_position != expected_position:
                raise ValueError("saved manifest position does not match phase progress")
        elif mode in {"phase_continuation", "s1_continuation"}:
            checkpoint_update = checkpoint_step(
                payload, allow_legacy_step=(mode == "s1_continuation"),
            )
            phase_update_start = checkpoint_update
            phase_manifest_start = (
                sampler.manifest_position if mode == "phase_continuation" else 0
            )
            # The new phase gets its own schedule. The historical S1 mode
            # intentionally starts data/RNG fresh; phase_continuation resumes them.
            for group in optimizer.param_groups:
                group["lr"] = learning_rate
                group["initial_lr"] = learning_rate
            scheduler = build_cosine_scheduler(
                optimizer, warmup_updates=warmup_updates,
                total_updates=schedule_updates,
            )
    start_update, end_update = resolve_update_window(
        mode, checkpoint_update=checkpoint_update, total_updates=total_updates,
        schedule_updates=schedule_updates,
    )
    if fixed_schedule and sampler.manifest_position + (end_update - start_update) > len(rows):
        raise ValueError(
            f"fixed manifest has {len(rows)} rows but position {sampler.manifest_position} "
            f"plus {end_update - start_update} requested updates exceeds it"
        )

    output_dir = Path(cfg["paths"]["output_dir"]).expanduser()
    output_dir.mkdir(parents=True, exist_ok=True)
    log_path = output_dir / "train.jsonl"
    if mode != "exact_resume":
        if checkpoint_path is not None and checkpoint_path.resolve().parent == output_dir.resolve():
            raise ValueError("fresh-schedule modes require a new output_dir")
        if log_path.exists() or any(output_dir.glob("step-*.pt")):
            raise ValueError("fresh-schedule modes require an unused output_dir")
    model.backbone.model.eval()
    adapter.train()

    for update_step in range(start_update, end_update):
        if fixed_schedule:
            row = sampler.sample_index(sampler.manifest_position)
        else:
            row = sampler.sample()
        features = load_features_for_row(row, data.get("cache_root"), device=device)
        target_ids = target_token_ids(backbone.tokenizer, row_target(row), device)
        result = model(
            features, row_question(row), target_ids,
            target_only_logits=target_only_logits,
        )
        loss = result["loss"]
        if not torch.isfinite(loss):
            raise FloatingPointError(f"nonfinite CE at update {update_step + 1}")

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        gradient_norm = torch.nn.utils.clip_grad_norm_(adapter.parameters(), gradient_clip)
        if not torch.isfinite(gradient_norm):
            raise FloatingPointError(f"nonfinite gradient at update {update_step + 1}")
        optimizer.step()
        scheduler.step()

        record = {
            "update": update_step + 1,
            "loss": float(loss.detach()),
            "gradient_norm": float(gradient_norm),
            "recording_id": row["recording_id"],
            "task": row.get("task", "beat_list"),
            "start_frame": row.get("start_frame"),
            "example_id": row.get("example_id"),
            "manifest_index": sampler.manifest_position - 1 if fixed_schedule else None,
            "mode": mode,
        }
        with log_path.open("a") as stream:
            stream.write(json.dumps(record) + "\n")

        checkpoint_every = int(training.get("checkpoint_every", 250))
        if checkpoint_every <= 0:
            raise ValueError("checkpoint_every must be positive")
        if (update_step + 1) % checkpoint_every == 0 or update_step + 1 == end_update:
            save_checkpoint(
                output_dir / f"step-{update_step + 1:06d}.pt",
                adapter=adapter, update_step=update_step + 1,
                optimizer=optimizer, scheduler=scheduler, sampler=sampler,
                config=cfg,
                metadata={
                    "mode": mode,
                    "seed": seed,
                    "objective": "ordinary autoregressive CE",
                    "device": str(device),
                    "train_manifest_sha256": manifest_hash,
                    "resume_signature": resume_signature,
                    "phase_update_start": phase_update_start,
                    "phase_manifest_start": phase_manifest_start,
                },
            )


if __name__ == "__main__":
    main()
