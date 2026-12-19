#!/usr/bin/env python3
"""Extract R0-R9 representations aligned to 50Hz and compute embedding geometry audit."""
from __future__ import annotations

import json
from pathlib import Path
import time

import numpy as np
import torch

from beatllm.adapters.multistream import FullResolutionRhythmAdapter
from beatllm.backbones.qwen import load_qwen
from beatllm.encoders.base import FeatureStream, MusicalFeatures
from beatllm.model import BeatLLM
from beatllm.representations.temporal import AnchorConfig, compose_question_embeddings, timestamp_token_ids
from beatllm.training import load_checkpoint

O2_250_CKPT = Path(
    "/disk3/jaehoon/BeatLLM-migration/length-agnostic-temporal-grounding/"
    "research/continuation_optimizer_audit/runs/O2/step-000250.pt"
)
QWEN_PATH = (
    "/disk3/hf_cache/mir_llm_embedding_poc_v2/hub/models--Qwen--Qwen3.5-9B/"
    "snapshots/c202236235762e1c871ad0ccb60c8ee5ba337b9a"
)
TRAIN_MANIFEST = Path("experiments/qc_retrieval/manifests/train_250.jsonl")
DEV_5S = Path("/disk3/jaehoon/BeatLLM-migration/artifacts/long_context_official/development_5s.jsonl")
DEV_10S = Path("/disk3/jaehoon/BeatLLM-migration/artifacts/long_context_official/development_10s.jsonl")

OUT_DIR = Path("experiments/representation_comprehension_audit")
CACHE_DIR = OUT_DIR / "cache"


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


def align_to_50hz(vals: torch.Tensor, src_times: torch.Tensor, target_times: torch.Tensor) -> torch.Tensor:
    """Nearest-neighbor align [M, D] stream with src_times [M] to target_times [N]."""
    dists = (target_times.unsqueeze(1) - src_times.unsqueeze(0)).abs()
    idx = dists.argmin(dim=1)
    return vals.index_select(0, idx)


def compute_geometry_stats(mat: np.ndarray, sample_max: int = 2000) -> dict:
    """Compute embedding geometry statistics on [N, D] matrix."""
    x = mat.astype(np.float32)
    if x.shape[0] > sample_max:
        rng = np.random.default_rng(20261219)
        x = x[rng.choice(x.shape[0], sample_max, replace=False)]
    norms = np.linalg.norm(x, axis=-1)
    rms = float(np.sqrt(np.mean(x ** 2)))
    dim_mean = np.mean(x, axis=0)
    dim_var = np.var(x, axis=0)
    # Centered SVD for effective rank
    xc = x - dim_mean[None, :]
    _, s, _ = np.linalg.svd(xc, full_matrices=False)
    s2 = s ** 2
    s_sum = float(np.sum(s2)) + 1e-12
    p = s2 / s_sum
    ent = float(-np.sum(p * np.log(p + 1e-12)))
    eff_rank = float(np.exp(ent))
    top10_var = float(np.sum(s2[:10]) / s_sum)
    # Anisotropy: mean pairwise cosine similarity on up to 256 vectors
    n_cos = min(256, x.shape[0])
    xn = x[:n_cos] / (np.linalg.norm(x[:n_cos], axis=-1, keepdims=True) + 1e-8)
    sim = xn @ xn.T
    tri = sim[np.triu_indices(n_cos, k=1)]
    aniso = float(np.mean(tri)) if tri.size else 0.0
    # Outlier dims: > 5x median abs dim std
    d_std = np.sqrt(dim_var)
    med_std = float(np.median(d_std)) + 1e-8
    outliers = int(np.sum(d_std > 5.0 * med_std))
    return {
        "n": int(x.shape[0]),
        "d": int(x.shape[1]),
        "rms": rms,
        "l2_norm_mean": float(np.mean(norms)),
        "l2_norm_std": float(np.std(norms)),
        "dim_mean_abs_max": float(np.max(np.abs(dim_mean))),
        "dim_var_mean": float(np.mean(dim_var)),
        "effective_rank": eff_rank,
        "top10_sv_var_ratio": top10_var,
        "anisotropy_mean_cos": aniso,
        "outlier_dims_5x_median_std": outliers,
    }


def extract_split_crops(
    rows: list[dict],
    adapter: FullResolutionRhythmAdapter,
    backbone,
    anchor_config: AnchorConfig,
    device: torch.device,
    layer_indices: dict[str, int],
) -> tuple[dict[str, list[np.ndarray]], list[dict], dict[str, np.ndarray]]:
    reps: dict[str, list[np.ndarray]] = {
        k: [] for k in [
            "R0_T", "R0_G", "R0_S", "R0_All",
            "R1_T", "R1_G", "R1_S", "R2", "R3_L0", "R3_L1", "R4",
            "R5", "R6", "R7", "R8", "R9",
            "ts_R5", "ts_R6", "ts_R7", "ts_R8", "ts_R9",
        ]
    }
    meta = []
    q_states = {"question_mean": [], "pre_answer": []}

    for i, row in enumerate(rows):
        features = load_feature_cache(row["feature_cache"], device=device)
        stream_names = ("transformer", "grid", "subgrid")
        values, times = [], []
        for s_name in stream_names:
            st = features.streams[s_name]
            m = st.valid[0] if st.valid is not None else torch.ones(st.values.shape[1], dtype=torch.bool, device=device)
            values.append(st.values[:, m].float())
            coords = st.times_s if st.times_s.ndim == 2 else st.times_s[None]
            times.append(coords[:, m].float())

        frame_count = int(values[0].shape[1])
        t_50 = times[0][0]

        with torch.inference_mode():
            # R0 (raw)
            r0_t = values[0][0]
            r0_g = align_to_50hz(values[1][0], times[1][0], t_50)
            r0_s = align_to_50hz(values[2][0], times[2][0], t_50)
            r0_all = torch.cat([r0_t, r0_g, r0_s], dim=-1)

            # R1 (after initial stream projections)
            chunks = values[0].split(adapter.transformer_layer_dim, dim=-1)
            xt = torch.cat([norm(c) for norm, c in zip(adapter.transformer_layer_norms, chunks)], dim=-1)
            p_t = adapter.transformer_proj(xt) + adapter.stream_embedding.weight[0]
            p_g = adapter.grid_proj(values[1]) + adapter.stream_embedding.weight[1]
            p_s = adapter.subgrid_proj(values[2]) + adapter.stream_embedding.weight[2]
            r1_t = p_t[0]
            r1_g = align_to_50hz(p_g[0], times[1][0], t_50)
            r1_s = align_to_50hz(p_s[0], times[2][0], t_50)

            # Add time projection to form R2
            def add_time(x, t):
                t = t.to(device=x.device, dtype=x.dtype)
                if t.ndim == 1:
                    t = t.unsqueeze(0)
                freq = torch.exp(torch.linspace(0, -8, 16, device=x.device, dtype=x.dtype))
                phase = t.unsqueeze(-1) * freq * (2.0 * torch.pi)
                pe = torch.cat((phase.sin(), phase.cos()), dim=-1)
                return x + adapter.time_projection(pe)

            outs = [add_time(p_t, times[0]), add_time(p_g, times[1]), add_time(p_s, times[2])]
            feat_cat = torch.cat(outs, dim=1)
            r2 = feat_cat[0, :frame_count]

            # R3 (after each contextualization layer)
            h = feat_cat
            r3_list = []
            for layer in adapter.context.layers:
                h = layer(h)
                r3_list.append(h[0, :frame_count])
            r3_l0, r3_l1 = r3_list[0], r3_list[1]

            # R4 (final 4096-D musical embedding)
            latents = adapter.output(h)
            r4 = latents[0, :frame_count]
            aux_lat = latents[0, frame_count:]
            aux_times = torch.cat((times[1][0], times[2][0]))

            # Build full Qwen sequence and track exact positions of each frame token & its last timestamp token
            groups = [timestamp_token_ids(backbone.tokenizer, f, anchor_config) for f in range(frame_count)]
            ts_ids = [tid for g in groups for tid in g]
            ts_lens = [len(g) for g in groups]
            ts_emb = backbone.embedding_layer(torch.tensor(ts_ids, dtype=torch.long, device=device))
            ts_fidx = torch.repeat_interleave(
                torch.arange(frame_count, device=device),
                torch.tensor(ts_lens, device=device),
            )
            ts_t = ts_fidx.to(torch.float64) / anchor_config.frame_rate_hz
            aux_mask = (aux_times >= -1e-6) & (aux_times < float(row["duration_s"]) - 1e-9)

            content = torch.cat([ts_emb, r4, aux_lat[aux_mask]], dim=0)
            # Track token type: 0=ts, 1=frame_latent, 2=aux
            tok_type = torch.cat([
                torch.zeros(ts_emb.shape[0], dtype=torch.long, device=device),
                torch.ones(frame_count, dtype=torch.long, device=device),
                torch.full((int(aux_mask.sum()),), 2, dtype=torch.long, device=device),
            ])
            tok_frame = torch.cat([
                ts_fidx,
                torch.arange(frame_count, device=device),
                torch.full((int(aux_mask.sum()),), -1, dtype=torch.long, device=device),
            ])
            coords_all = torch.cat([ts_t, t_50.to(torch.float64), aux_times[aux_mask].to(torch.float64)])
            order = torch.argsort(coords_all, stable=True)
            musical = content.index_select(0, order).unsqueeze(0)
            ord_type = tok_type.index_select(0, order)
            ord_frame = tok_frame.index_select(0, order)

            frame_pos = torch.where(ord_type == 1)[0]
            # Use last timestamp token of each frame
            ts_last_pos = []
            for f in range(frame_count):
                hits = torch.where((ord_type == 0) & (ord_frame == f))[0]
                ts_last_pos.append(hits[-1])
            ts_pos = torch.stack(ts_last_pos)

            q = "List every beat and downbeat in this excerpt with its timestamp and type (B or DB)."
            q_ids = backbone.chat_ids([{"role": "user", "content": q}], enable_thinking=False, add_generation_prompt=True)
            inp = compose_question_embeddings(musical, q_ids, backbone.embedding_layer)
            out_q = backbone.model(inputs_embeds=inp, output_hidden_states=True, use_cache=False)

            hs = out_q.hidden_states
            for rk, li in layer_indices.items():
                h_l = hs[li][0]
                reps[rk].append(h_l.index_select(0, frame_pos).float().cpu().numpy().astype(np.float16))
                reps[f"ts_{rk}"].append(h_l.index_select(0, ts_pos).float().cpu().numpy().astype(np.float16))

            # Question and pre-answer hidden states at final layer
            h_last = hs[layer_indices["R9"]][0].float().cpu().numpy()
            q_start = musical.shape[1]
            q_states["question_mean"].append(h_last[q_start:].mean(axis=0).astype(np.float16))
            q_states["pre_answer"].append(h_last[-1].astype(np.float16))

        for name, tensor in [
            ("R0_T", r0_t), ("R0_G", r0_g), ("R0_S", r0_s), ("R0_All", r0_all),
            ("R1_T", r1_t), ("R1_G", r1_g), ("R1_S", r1_s),
            ("R2", r2), ("R3_L0", r3_l0), ("R3_L1", r3_l1), ("R4", r4),
        ]:
            reps[name].append(tensor.float().cpu().numpy().astype(np.float16))

        meta.append({
            "recording_id": row["recording_id"],
            "corpus": row["corpus"],
            "duration_s": float(row["duration_s"]),
            "start_frame": int(row["start_frame"]),
            "frame_count": frame_count,
            "target_frames": [int(x) for x in row["target_frames"]],
            "target_downbeat_frames": [int(x) for x in row.get("target_downbeat_frames", [])] if row.get("target_downbeat_frames") is not None else [],
        })
        if (i + 1) % 10 == 0 or (i + 1) == len(rows):
            print(f"  extracted {i+1}/{len(rows)} crops", flush=True)

    q_out = {k: np.stack(v, axis=0) for k, v in q_states.items()}
    return reps, meta, q_out


def select_unique_crops(rows: list[dict], max_crops: int = 24) -> list[dict]:
    seen = set()
    selected = []
    for r in rows:
        if r.get("target_downbeat_frames") is None or r.get("duration_s", 99) > 10.1:
            continue
        if r["recording_id"] in seen:
            continue
        seen.add(r["recording_id"])
        selected.append(r)
        if len(selected) >= max_crops:
            break
    return selected


def main():
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    dev_all = read_jsonl(DEV_5S) + read_jsonl(DEV_10S)
    all_unique = select_unique_crops(dev_all, max_crops=60)
    # Deterministic recording-disjoint split (no BeatLLM training, probe-only split)
    train_crops = all_unique[:24]
    train_recs = {r["recording_id"] for r in train_crops}
    dev_crops = [r for r in all_unique[24:] if r["recording_id"] not in train_recs][:24]

    print(f"Selected {len(train_crops)} train crops and {len(dev_crops)} dev crops (recording-disjoint).", flush=True)

    backbone = load_qwen(
        QWEN_PATH, revision="c202236235762e1c871ad0ccb60c8ee5ba337b9a",
        dtype="bfloat16", device_map="cuda:0", local_files_only=True,
    )
    backbone.freeze()
    device = backbone.embedding_layer.weight.device
    hidden_size = int(backbone.embedding_layer.weight.shape[1])

    num_layers = int(getattr(backbone.model.config, "num_hidden_layers", None) or backbone.model.config.text_config.num_hidden_layers)
    layer_indices = {
        "R5": 0,
        "R6": num_layers // 4,
        "R7": num_layers // 2,
        "R8": (3 * num_layers) // 4,
        "R9": num_layers,
    }
    print(f"Qwen num_hidden_layers={num_layers}, extraction indices={layer_indices}", flush=True)

    adapter = FullResolutionRhythmAdapter(
        transformer_dim=1024, grid_dim=101, subgrid_dim=536,
        llm_dim=hidden_size, width=256, heads=8, layers=2,
    ).to(device)
    load_checkpoint(O2_250_CKPT, adapter=adapter, mode="weights_only", strict=True, map_location=device)
    adapter.eval()

    anchor_config = AnchorConfig(frame_rate_hz=50.0, decimals=2, coordinate_version="v2_crop_relative")

    print("Extracting train crops...", flush=True)
    tr_reps, tr_meta, tr_q = extract_split_crops(train_crops, adapter, backbone, anchor_config, device, layer_indices)
    print("Extracting dev crops...", flush=True)
    dv_reps, dv_meta, dv_q = extract_split_crops(dev_crops, adapter, backbone, anchor_config, device, layer_indices)

    # Save concatenated caches
    np.savez_compressed(CACHE_DIR / "train_reps.npz", **{k: np.concatenate(v, axis=0) for k, v in tr_reps.items()}, **tr_q)
    np.savez_compressed(CACHE_DIR / "dev_reps.npz", **{k: np.concatenate(v, axis=0) for k, v in dv_reps.items()}, **dv_q)
    (CACHE_DIR / "train_meta.json").write_text(json.dumps(tr_meta, indent=2))
    (CACHE_DIR / "dev_meta.json").write_text(json.dumps(dv_meta, indent=2))

    # Representation inventory
    inventory = {
        "layer_indices": layer_indices,
        "num_qwen_layers": num_layers,
        "train_crops": len(tr_meta),
        "dev_crops": len(dv_meta),
        "train_frames": int(sum(m["frame_count"] for m in tr_meta)),
        "dev_frames": int(sum(m["frame_count"] for m in dv_meta)),
        "representations": {k: {"dim": int(v[0].shape[-1]), "dtype": "float16"} for k, v in tr_reps.items()},
    }
    (OUT_DIR / "representation_inventory.json").write_text(json.dumps(inventory, indent=2))

    # Embedding geometry audit (including token-type comparisons)
    print("Computing embedding geometry audit...", flush=True)
    geometry = {}
    for k in ["R0_T", "R0_G", "R0_S", "R1_T", "R1_G", "R1_S", "R2", "R3_L0", "R3_L1", "R4", "R5", "R6", "R7", "R8", "R9", "ts_R5", "ts_R6", "ts_R7", "ts_R8", "ts_R9"]:
        geometry[k] = compute_geometry_stats(np.concatenate(dv_reps[k], axis=0))

    # Token-type input embeddings
    with torch.inference_mode():
        ts_ids = [tid for f in range(0, 500, 5) for tid in timestamp_token_ids(backbone.tokenizer, f, anchor_config)]
        ts_e = backbone.embedding_layer(torch.tensor(ts_ids, device=device)).float().cpu().numpy()
        nl_ids = backbone.tokenizer("The quick brown fox jumps over the lazy dog and listens to music in the concert hall.", add_special_tokens=False)["input_ids"]
        nl_e = backbone.embedding_layer(torch.tensor(nl_ids, device=device)).float().cpu().numpy()
        num_ids = backbone.tokenizer("0 1 2 3 4 5 6 7 8 9 10 12 20 30 0.50 1.24 4.96 12.34", add_special_tokens=False)["input_ids"]
        num_e = backbone.embedding_layer(torch.tensor(num_ids, device=device)).float().cpu().numpy()
        q_ids = backbone.tokenizer("What is the first beat strictly after 2.40 seconds? Estimate the tempo in BPM and beats per bar.", add_special_tokens=False)["input_ids"]
        q_e = backbone.embedding_layer(torch.tensor(q_ids, device=device)).float().cpu().numpy()

    geometry["tok_timestamp_emb"] = compute_geometry_stats(ts_e)
    geometry["tok_natural_lang_emb"] = compute_geometry_stats(nl_e)
    geometry["tok_numeric_emb"] = compute_geometry_stats(num_e)
    geometry["tok_question_emb"] = compute_geometry_stats(q_e)

    (OUT_DIR / "embedding_geometry.json").write_text(json.dumps(geometry, indent=2))
    print(f"Done in {time.perf_counter()-t0:.1f}s. Saved inventory and embedding_geometry.json.", flush=True)


if __name__ == "__main__":
    main()
