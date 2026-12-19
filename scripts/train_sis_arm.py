#!/usr/bin/env python3
"""Train Arm A (control), B (full structured), or C (compact structured) from O2-250."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import random
import time

import numpy as np
import torch

from beatllm.adapters.multistream import FullResolutionRhythmAdapter
from beatllm.backbones.qwen import load_qwen
from beatllm.encoders.base import FeatureStream, MusicalFeatures
from beatllm.model import BeatLLM
from beatllm.representations.temporal import AnchorConfig, compose_question_embeddings, interleave_explicit_anchors
from beatllm.training import build_cosine_scheduler, load_checkpoint, save_checkpoint, sha256_file

O2_250_CKPT = Path(
    "/disk3/jaehoon/BeatLLM-migration/length-agnostic-temporal-grounding/"
    "research/continuation_optimizer_audit/runs/O2/step-000250.pt"
)
QWEN_PATH = (
    "/disk3/hf_cache/mir_llm_embedding_poc_v2/hub/models--Qwen--Qwen3.5-9B/"
    "snapshots/c202236235762e1c871ad0ccb60c8ee5ba337b9a"
)
MANIFEST_DIR = Path("experiments/structured_intermediate_supervision/manifests")
SEALED_CORPORA = {"gtzan"}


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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--arm", required=True, choices=["A", "B", "C"])
    parser.add_argument("--updates", type=int, default=250)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--warmup", type=int, default=25)
    parser.add_argument("--seed", type=int, default=20261218)
    args = parser.parse_args()

    out_dir = Path(f"experiments/structured_intermediate_supervision/runs/arm_{args.arm}")
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = read_jsonl(MANIFEST_DIR / f"train_arm_{args.arm}.jsonl")
    if any(str(r.get("corpus", "")).lower() in SEALED_CORPORA or str(r.get("split", "")).lower() != "train" for r in rows):
        raise ValueError("training manifest must contain train split only")

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
        torch.cuda.reset_peak_memory_stats()

    backbone = load_qwen(
        QWEN_PATH, revision="c202236235762e1c871ad0ccb60c8ee5ba337b9a",
        dtype="bfloat16", device_map="cuda:0", local_files_only=True,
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
    optimizer = torch.optim.AdamW(trainable_params, lr=args.lr, weight_decay=0.01)
    scheduler = build_cosine_scheduler(optimizer, warmup_updates=args.warmup, total_updates=args.updates)

    print(f"[SIS Arm {args.arm}] O2-250 sha={o2_sha[:12]} params={total_params} updates={args.updates}", flush=True)
    adapter.train()

    rng = random.Random(args.seed)
    order = list(range(len(rows)))
    rng.shuffle(order)

    losses, interm_losses, ans_losses, total_toks = [], [], [], 0
    t_start = time.perf_counter()

    with (out_dir / "train_log.jsonl").open("w") as log_f:
        for step in range(1, args.updates + 1):
            row = rows[order[(step - 1) % len(order)]]
            features = load_feature_cache(row["feature_cache"], device=device)
            question = str(row.get("train_question") or row["question"])
            interm_text = str(row.get("target_interm", ""))
            ans_text = str(row.get("target_answer", row["target_response"]))

            interm_ids = backbone.tokenizer(interm_text, add_special_tokens=False)["input_ids"] if interm_text else []
            ans_ids = backbone.tokenizer(ans_text, add_special_tokens=False)["input_ids"] + [int(backbone.tokenizer.eos_token_id)]
            all_t_ids = torch.tensor(interm_ids + ans_ids, dtype=torch.long, device=device).unsqueeze(0)
            n_interm = len(interm_ids)
            n_ans = len(ans_ids)
            total_toks += n_interm + n_ans

            optimizer.zero_grad(set_to_none=True)
            fl, ft, al, at = model.adapter_inputs(features)
            musical = interleave_explicit_anchors(fl, ft, al, at, backbone.tokenizer, backbone.embedding_layer, anchor_config)
            q_ids = backbone.chat_ids([{"role": "user", "content": question}], enable_thinking=False, add_generation_prompt=True)
            prompt_embeds = compose_question_embeddings(musical, q_ids, backbone.embedding_layer)
            prompt_len = int(prompt_embeds.shape[1])

            t_embeds = backbone.embedding_layer(all_t_ids)
            full_embeds = torch.cat((prompt_embeds, t_embeds), dim=1)
            attn_mask = torch.ones(full_embeds.shape[:2], dtype=torch.long, device=device)
            start = prompt_len - 1
            positions = torch.arange(start, start + all_t_ids.shape[1], device=device)

            out = backbone.model(
                inputs_embeds=full_embeds,
                attention_mask=attn_mask,
                return_dict=True,
                logits_to_keep=positions,
            )
            logits = out.logits.float().reshape(-1, out.logits.shape[-1])
            labels = all_t_ids.reshape(-1)
            per_tok = torch.nn.functional.cross_entropy(logits, labels, reduction="none")

            if n_interm > 0:
                l_interm = per_tok[:n_interm].mean()
                l_ans = per_tok[n_interm:].mean()
                loss = 0.5 * l_interm + 0.5 * l_ans
                li_val, la_val = float(l_interm.detach().item()), float(l_ans.detach().item())
            else:
                l_ans = per_tok.mean()
                loss = l_ans
                li_val, la_val = None, float(l_ans.detach().item())

            loss.backward()
            grad_norm = float(torch.nn.utils.clip_grad_norm_(trainable_params, 1.0).item())
            optimizer.step()
            scheduler.step()

            lv = float(loss.detach().item())
            losses.append(lv)
            ans_losses.append(la_val)
            if li_val is not None:
                interm_losses.append(li_val)

            log_f.write(json.dumps({
                "step": step, "arm": args.arm, "task": row["task"], "duration_s": float(row["duration_s"]),
                "loss": lv, "interm_loss": li_val, "ans_loss": la_val,
                "target_tokens": n_interm + n_ans, "interm_tokens": n_interm, "ans_tokens": n_ans,
                "grad_norm": grad_norm, "lr": float(scheduler.get_last_lr()[0]),
                "elapsed_s": time.perf_counter() - t_start,
            }) + "\n")

            if step % 50 == 0 or step == args.updates:
                print(f"[SIS Arm {args.arm}] step {step}/{args.updates} loss={lv:.4f} avg50={np.mean(losses[-50:]):.4f} grad={grad_norm:.3f}", flush=True)
                save_checkpoint(
                    out_dir / f"step-{step:06d}.pt",
                    adapter=adapter, update_step=step, optimizer=optimizer, scheduler=scheduler,
                    metadata={"arm": args.arm, "o2_250_sha256": o2_sha, "loss_rule": "0.5*interm+0.5*ans"},
                )

    peak_gib = torch.cuda.max_memory_allocated() / (1024 ** 3) if torch.cuda.is_available() else 0.0
    total_s = time.perf_counter() - t_start
    final_ckpt = out_dir / f"step-{args.updates:06d}.pt"
    summary = {
        "arm": args.arm,
        "updates": args.updates,
        "trainable_params": total_params,
        "loss_weighting": "0.5 * token_mean(interm) + 0.5 * token_mean(ans) for structured relational; token_mean(ans) otherwise",
        "total_target_tokens": total_toks,
        "total_seconds": total_s,
        "throughput_upd_per_s": args.updates / max(total_s, 1e-6),
        "peak_gpu_gib": peak_gib,
        "loss_first25": float(np.mean(losses[:25])),
        "loss_last25": float(np.mean(losses[-25:])),
        "mean_interm_loss": float(np.mean(interm_losses)) if interm_losses else None,
        "mean_ans_loss": float(np.mean(ans_losses)),
        "final_ckpt": str(final_ckpt),
        "final_ckpt_sha256": sha256_file(final_ckpt),
    }
    (out_dir / "train_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"[SIS Arm {args.arm}] DONE in {total_s:.1f}s ({summary['throughput_upd_per_s']:.3f} upd/s), peak={peak_gib:.2f} GiB", flush=True)


if __name__ == "__main__":
    main()
