#!/usr/bin/env python3
"""Train one Phase II infusion arm (A, B, C, D, or E) from O2-250."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import random
import time

import torch

from beatllm.adapters.multistream import FullResolutionRhythmAdapter
from beatllm.backbones.qwen import load_qwen
from beatllm.encoders.base import FeatureStream, MusicalFeatures
from beatllm.model import BeatLLM
from beatllm.representations.infusion import (
    build_fused_musical_sequence,
    load_pruning_mask,
    make_random_matched_mask,
    timestamp_tokens_and_frame_map,
)
from beatllm.representations.temporal import AnchorConfig, compose_question_embeddings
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
            streams, info["frame_rate_hz"], info["duration_s"],
            info["excerpt_start_s"], info["schema_version"],
            info["encoder"], info["encoder_revision"],
            {**info.get("metadata", {}), "source_hash": info.get("source_hash")},
        )
    features.validate()
    return features


import numpy as np  # noqa: E402


def target_token_ids(tokenizer, text: str, device: torch.device) -> torch.Tensor:
    ids = tokenizer(text, add_special_tokens=False)["input_ids"]
    ids.append(int(tokenizer.eos_token_id))
    return torch.tensor(ids, dtype=torch.long, device=device).unsqueeze(0)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--arm", required=True, choices=["A", "B", "C", "D", "E"])
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=20261218)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--warmup", type=int, default=25)
    parser.add_argument("--updates", type=int, default=250)
    parser.add_argument("--residual-scale", type=float, default=0.25)
    parser.add_argument("--save-every", type=int, default=50)
    args = parser.parse_args()

    out_dir = args.out_dir or Path(f"experiments/timestamp_latent_infusion/runs/arm_{args.arm}")
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = read_jsonl(TRAIN_MANIFEST)
    if any(str(r.get("corpus", "")).lower() in SEALED_CORPORA or str(r.get("split", "")).lower() != "train" for r in rows):
        raise ValueError("training manifest must contain train split only")

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
        torch.cuda.reset_peak_memory_stats()

    learned_mask, prov = load_pruning_mask()
    random_mask = make_random_matched_mask(d=prov.d, k=prov.k, seed=20261219)

    mask = None
    if args.arm in {"B", "C"}:
        mask = learned_mask
    elif args.arm == "E":
        mask = random_mask
    infuse_music = args.arm in {"C", "D", "E"}
    remove_musical_tokens = args.arm in {"C", "D", "E"}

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

    anchor_config = AnchorConfig(frame_rate_hz=50.0, decimals=2, coordinate_version="v2_crop_relative")
    model = BeatLLM(adapter, backbone, anchor_config, temporal_mode="explicit_anchor", anchor_embedding_mode="native")

    if hasattr(backbone.model, "gradient_checkpointing_enable"):
        backbone.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        backbone.model.config.use_cache = False
        backbone.model.train()
        for mod in backbone.model.modules():
            if isinstance(mod, torch.nn.modules.dropout._DropoutNd):
                mod.eval()

    trainable_params = list(adapter.parameters())
    total_params = sum(p.numel() for p in trainable_params if p.requires_grad)
    warmup = min(args.warmup, max(1, args.updates // 10)) if args.updates < 100 else args.warmup
    optimizer = torch.optim.AdamW(trainable_params, lr=args.lr, weight_decay=0.01)
    scheduler = build_cosine_scheduler(optimizer, warmup_updates=warmup, total_updates=args.updates)

    print(
        f"[Arm {args.arm}] O2-250 sha={o2_sha[:12]} trainable_params={total_params} "
        f"updates={args.updates} residual_scale={args.residual_scale} "
        f"infuse={infuse_music} remove_music_tok={remove_musical_tokens}",
        flush=True,
    )

    adapter.train()
    rng = random.Random(args.seed)
    order = list(range(len(rows)))
    rng.shuffle(order)

    log_path = out_dir / "train_log.jsonl"
    losses = []
    t_start = time.perf_counter()

    with log_path.open("w") as log_f:
        for step in range(1, args.updates + 1):
            row = rows[order[(step - 1) % len(order)]]
            features = load_feature_cache(row["feature_cache"], device=device)
            question = row_question(row)
            target = row_target(row)
            t_ids = target_token_ids(backbone.tokenizer, target, device)

            optimizer.zero_grad(set_to_none=True)
            fl, ft, al, at = model.adapter_inputs(features)
            musical = build_fused_musical_sequence(
                fl, ft, al, at,
                backbone.tokenizer, backbone.embedding_layer, anchor_config,
                mask=mask, norm_policy="match",
                infuse_music=infuse_music,
                remove_musical_tokens=remove_musical_tokens,
                residual_scale=args.residual_scale,
            )
            q_ids = backbone.chat_ids([{"role": "user", "content": question}], enable_thinking=False, add_generation_prompt=True)
            prompt_embeds = compose_question_embeddings(musical, q_ids, backbone.embedding_layer)
            prompt_len = int(prompt_embeds.shape[1])

            t_embeds = backbone.embedding_layer(t_ids)
            full_embeds = torch.cat((prompt_embeds, t_embeds), dim=1)
            attn_mask = torch.ones(full_embeds.shape[:2], dtype=torch.long, device=device)
            start = prompt_len - 1
            positions = torch.arange(start, start + t_ids.shape[1], device=device)

            out = backbone.model(
                inputs_embeds=full_embeds,
                attention_mask=attn_mask,
                return_dict=True,
                logits_to_keep=positions,
            )
            logits = out.logits
            loss = torch.nn.functional.cross_entropy(
                logits.float().reshape(-1, logits.shape[-1]),
                t_ids.reshape(-1),
            )
            loss.backward()

            out_proj_grad = 0.0
            for p in adapter.output.parameters():
                if p.grad is not None:
                    out_proj_grad += float(p.grad.detach().float().pow(2).sum().item())
            out_proj_grad = out_proj_grad ** 0.5

            grad_norm = float(torch.nn.utils.clip_grad_norm_(trainable_params, 1.0).item())
            optimizer.step()
            scheduler.step()

            # Compute residual RMS diagnostic
            with torch.no_grad():
                ae, fidx, _ = timestamp_tokens_and_frame_map(
                    fl.shape[0], backbone.tokenizer, backbone.embedding_layer, anchor_config, device,
                )
                ts_rms = float(ae.float().pow(2).mean().sqrt().item())
                if infuse_music:
                    inv_m = (1.0 - mask.to(device=device, dtype=torch.float32)) if mask is not None else 1.0
                    inj = (fl.index_select(0, fidx).float() * inv_m) * args.residual_scale
                    inj_rms = float(inj.pow(2).mean().sqrt().item())
                else:
                    inj_rms = 0.0

            loss_val = float(loss.detach().item())
            losses.append(loss_val)
            rec = {
                "step": step,
                "arm": args.arm,
                "task": row["task"],
                "duration_s": float(row["duration_s"]),
                "loss": loss_val,
                "grad_norm": grad_norm,
                "output_proj_grad_norm": out_proj_grad,
                "ts_rms": ts_rms,
                "injected_residual_rms": inj_rms,
                "residual_to_ts_rms_ratio": inj_rms / max(ts_rms, 1e-8),
                "prompt_tokens": prompt_len,
                "lr": float(scheduler.get_last_lr()[0]),
                "elapsed_s": time.perf_counter() - t_start,
            }
            log_f.write(json.dumps(rec) + "\n")

            if step % 25 == 0 or step == args.updates:
                print(
                    f"[Arm {args.arm}] step {step}/{args.updates} loss={loss_val:.4f} "
                    f"avg25={sum(losses[-25:])/len(losses[-25:]):.4f} grad={grad_norm:.3f} "
                    f"inj_rms/ts={rec['residual_to_ts_rms_ratio']:.3f} toks={prompt_len}",
                    flush=True,
                )

            if step % args.save_every == 0 or step == args.updates:
                ckpt_file = out_dir / f"step-{step:06d}.pt"
                save_checkpoint(
                    ckpt_file,
                    adapter=adapter,
                    optimizer=optimizer,
                    scheduler=scheduler,
                    update_step=step,
                    metadata={
                        "arm": args.arm,
                        "o2_250_sha256": o2_sha,
                        "residual_scale": args.residual_scale,
                        "mask_source": prov.source_path if mask is not None else None,
                        "mask_sha256": prov.sha256 if args.arm in {"B", "C"} else None,
                    },
                )

    peak_gib = torch.cuda.max_memory_allocated() / (1024 ** 3) if torch.cuda.is_available() else 0.0
    total_s = time.perf_counter() - t_start
    final_ckpt = out_dir / f"step-{args.updates:06d}.pt"
    summary = {
        "arm": args.arm,
        "updates": args.updates,
        "trainable_params": total_params,
        "residual_scale": args.residual_scale,
        "total_seconds": total_s,
        "throughput_upd_per_s": args.updates / max(total_s, 1e-6),
        "peak_gpu_gib": peak_gib,
        "loss_first25": sum(losses[:25]) / min(25, len(losses)),
        "loss_last25": sum(losses[-25:]) / min(25, len(losses)),
        "final_ckpt": str(final_ckpt),
        "final_ckpt_sha256": sha256_file(final_ckpt),
    }
    (out_dir / f"train_summary_{args.updates}.json").write_text(json.dumps(summary, indent=2))
    print(f"[Arm {args.arm}] DONE in {total_s:.1f}s ({summary['throughput_upd_per_s']:.3f} upd/s), peak={peak_gib:.2f} GiB", flush=True)


if __name__ == "__main__":
    main()
