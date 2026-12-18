#!/usr/bin/env python3
"""Train one experimental arm (A, B, C, or D) for 250 updates from O2-250."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import random
import time

import torch

from _common import load_features_for_row, target_token_ids
from beatllm.adapters.multistream import FullResolutionRhythmAdapter
from beatllm.adapters.retrieval import ResidualCrossAttentionRetriever
from beatllm.backbones.qwen import load_qwen
from beatllm.data.datasets import SEALED_CORPORA, read_jsonl
from beatllm.model import BeatLLM
from beatllm.representations.temporal import AnchorConfig
from beatllm.tasks import row_question, row_target
from beatllm.training import build_cosine_scheduler, load_checkpoint, save_checkpoint, sha256_file

O2_250_CKPT = Path(
    "/disk3/jaehoon/BeatLLM-migration/length-agnostic-temporal-grounding/"
    "research/continuation_optimizer_audit/runs/O2/step-000250.pt"
)
QWEN_PATH = (
    "/disk3/hf_cache/mir_llm_embedding_poc_v2/hub/models--Qwen--Qwen3.5-9B/"
    "snapshots/c202236235762e1c871ad0ccb60c8ee5ba337b9a"
)
TRAIN_MANIFEST = Path("experiments/qc_retrieval/manifests/train_250.jsonl")


def count_trainable_params(module: torch.nn.Module | None) -> int:
    if module is None:
        return 0
    return sum(p.numel() for p in module.parameters() if p.requires_grad)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--arm", required=True, choices=["A", "B", "C", "D"])
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=20261218)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--warmup", type=int, default=25)
    parser.add_argument("--updates", type=int, default=250)
    args = parser.parse_args()

    out_dir = args.out_dir or Path(f"experiments/qc_retrieval/runs/arm_{args.arm}")
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = read_jsonl(TRAIN_MANIFEST)
    if len(rows) < args.updates:
        raise ValueError(f"manifest has {len(rows)} rows < {args.updates}")
    if any(str(r.get("corpus", "")).lower() in SEALED_CORPORA or str(r.get("split", "")).lower() != "train" for r in rows):
        raise ValueError("training manifest must contain train split only")

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
        torch.cuda.reset_peak_memory_stats()

    backbone = load_qwen(
        QWEN_PATH,
        revision="c202236235762e1c871ad0ccb60c8ee5ba337b9a",
        dtype="bfloat16",
        device_map="cuda:0",
        local_files_only=True,
    )

    device = backbone.embedding_layer.weight.device
    hidden_size = int(backbone.embedding_layer.weight.shape[1])
    adapter = FullResolutionRhythmAdapter(
        transformer_dim=1024, grid_dim=101, subgrid_dim=536,
        llm_dim=hidden_size, width=256, heads=8, layers=2,
    ).to(device)

    load_checkpoint(O2_250_CKPT, adapter=adapter, mode="weights_only", strict=True, map_location=device)
    o2_sha = sha256_file(O2_250_CKPT)

    retriever = None
    if args.arm in {"B", "C"}:
        retriever = ResidualCrossAttentionRetriever(
            width=256, heads=8, llm_dim=hidden_size,
            init_alpha=0.01, init_out_std=0.01,
        ).to(device)

    model = BeatLLM(
        adapter,
        backbone,
        AnchorConfig(frame_rate_hz=50.0, decimals=2, coordinate_version="v2_crop_relative"),
        temporal_mode="explicit_anchor",
        anchor_embedding_mode="native",
        retriever=retriever,
        question_conditioned=(args.arm == "C"),
        question_first=(args.arm == "D"),
    )
    if hasattr(backbone.model, "gradient_checkpointing_enable"):
        backbone.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        backbone.model.config.use_cache = False
        backbone.model.train()
        for mod in backbone.model.modules():
            if isinstance(mod, torch.nn.modules.dropout._DropoutNd):
                mod.eval()

    trainable_params = list(adapter.parameters()) + (list(retriever.parameters()) if retriever is not None else [])
    optimizer = torch.optim.AdamW(trainable_params, lr=args.lr, weight_decay=0.01)
    scheduler = build_cosine_scheduler(optimizer, warmup_updates=args.warmup, total_updates=args.updates)

    adapter_params = count_trainable_params(adapter)
    retriever_params = count_trainable_params(retriever)
    total_params = adapter_params + retriever_params
    print(f"[Arm {args.arm}] O2-250 sha={o2_sha[:12]} adapter_params={adapter_params} retriever_params={retriever_params} total={total_params}", flush=True)

    adapter.train()
    if retriever is not None:
        retriever.train()

    log_path = out_dir / "train_log.jsonl"
    t0 = time.perf_counter()
    losses = []
    with log_path.open("w") as log_f:
        for step in range(args.updates):
            row = rows[step]
            features = load_features_for_row(row, cache_root=None, device=device)
            question = row_question(row)
            target_text = row_target(row, frame_rate_hz=50.0, decimals=2)
            target_ids = target_token_ids(backbone.tokenizer, target_text, device)

            optimizer.zero_grad(set_to_none=True)
            out = model(
                features,
                question,
                target_ids=target_ids,
                enable_thinking=False,
                target_only_logits=True,
            )
            loss = out["loss"]
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
            optimizer.step()
            scheduler.step()

            loss_val = float(loss.detach().cpu())
            losses.append(loss_val)
            entry = {
                "step": step + 1,
                "task": row.get("task"),
                "duration_s": float(row.get("crop_duration_s", row.get("duration_s", 0))),
                "loss": loss_val,
                "lr": float(scheduler.get_last_lr()[0]),
                "input_tokens": int(out["model_input"].inputs_embeds.shape[1]),
                "alpha": float(retriever.alpha.detach().cpu()) if retriever is not None else None,
            }
            log_f.write(json.dumps(entry) + "\n")
            if (step + 1) % 25 == 0 or step == 0:
                elapsed = time.perf_counter() - t0
                print(
                    f"[Arm {args.arm}] step={step+1}/{args.updates} loss={loss_val:.4f} "
                    f"mean25={sum(losses[-25:])/len(losses[-25:]):.4f} "
                    f"alpha={entry['alpha']} elapsed={elapsed:.1f}s",
                    flush=True,
                )

    total_time = time.perf_counter() - t0
    peak_alloc_gib = torch.cuda.max_memory_allocated() / (1024 ** 3) if torch.cuda.is_available() else 0.0
    peak_res_gib = torch.cuda.max_memory_reserved() / (1024 ** 3) if torch.cuda.is_available() else 0.0

    extra_modules = {"retriever": retriever} if retriever is not None else None
    ckpt_path = out_dir / "step-000250.pt"
    ckpt_sha = save_checkpoint(
        ckpt_path,
        adapter=adapter,
        update_step=args.updates,
        optimizer=optimizer,
        scheduler=scheduler,
        extra_modules=extra_modules,
        config={"arm": args.arm, "lr": args.lr, "warmup": args.warmup, "updates": args.updates, "seed": args.seed},
        metadata={"base_checkpoint_sha256": o2_sha, "train_manifest_sha256": sha256_file(TRAIN_MANIFEST)},
    )

    summary = {
        "arm": args.arm,
        "base_checkpoint": str(O2_250_CKPT),
        "base_checkpoint_sha256": o2_sha,
        "final_checkpoint": str(ckpt_path),
        "final_checkpoint_sha256": ckpt_sha,
        "adapter_params": adapter_params,
        "retriever_params": retriever_params,
        "total_trainable_params": total_params,
        "updates": args.updates,
        "runtime_s": total_time,
        "updates_per_s": args.updates / total_time,
        "peak_allocated_gib": peak_alloc_gib,
        "peak_reserved_gib": peak_res_gib,
        "final_alpha": float(retriever.alpha.detach().cpu()) if retriever is not None else None,
        "mean_loss_first25": sum(losses[:25]) / 25,
        "mean_loss_last25": sum(losses[-25:]) / 25,
    }
    (out_dir / "training_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"[Arm {args.arm}] DONE in {total_time:.1f}s ({args.updates/total_time:.3f} upd/s), peak={peak_alloc_gib:.2f} GiB", flush=True)


if __name__ == "__main__":
    main()
