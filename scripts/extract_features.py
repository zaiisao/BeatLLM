#!/usr/bin/env python3
"""Extract frozen crop-local Explore This features into external NPZ caches."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from beatllm.data.datasets import read_jsonl
from beatllm.data.features import crop_key, read_spectrogram_crop, save_feature_cache
from beatllm.encoders.explore_this import ExploreThisEncoder
from _common import load_yaml


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", help="optional local feature-extraction YAML")
    parser.add_argument("--manifest", help="train/development/inference crop manifest")
    parser.add_argument("--checkpoint", help="frozen Explore This checkpoint")
    parser.add_argument("--cache", help="external cache directory")
    parser.add_argument("--output-manifest", help="derived manifest path; defaults under cache directory")
    parser.add_argument("--expected-checkpoint-sha256", help="reject any checkpoint with a different SHA-256")
    parser.add_argument("--upstream-root", help="pinned Explore This source checkout")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--feature-version", choices=("v1", "v2"))
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    config = load_yaml(args.config) if args.config else {}
    encoder_cfg = config.get("encoder", {})
    args.manifest = args.manifest or config.get("manifest")
    args.checkpoint = args.checkpoint or encoder_cfg.get("checkpoint")
    args.cache = args.cache or config.get("cache")
    args.output_manifest = args.output_manifest or config.get("output_manifest")
    args.expected_checkpoint_sha256 = (args.expected_checkpoint_sha256 or
                                       encoder_cfg.get("sha256"))
    args.upstream_root = args.upstream_root or encoder_cfg.get("upstream_root")
    args.feature_version = args.feature_version or encoder_cfg.get("feature_version", "v2")
    missing = [name for name in ("manifest", "checkpoint", "cache") if not getattr(args, name)]
    if missing:
        parser.error(f"provide {missing} via CLI or --config")
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable; refusing CPU fallback")
    checkpoint = Path(args.checkpoint).expanduser()
    encoder_hash = sha256(checkpoint)
    if args.expected_checkpoint_sha256 and encoder_hash != args.expected_checkpoint_sha256:
        raise RuntimeError(f"Explore This checkpoint SHA-256 mismatch: {encoder_hash}")
    encoder = ExploreThisEncoder(checkpoint, device, args.feature_version, args.upstream_root)
    cache_root = Path(args.cache).expanduser()
    rows = read_jsonl(args.manifest)
    output = []
    for index, row in enumerate(rows):
        if row.get("corpus", "").lower() == "gtzan" or row.get("split") not in {"train", "development", "inference"}:
            raise RuntimeError("feature extraction accepts only train/development/inference non-GTZAN rows")
        start = int(row["start_frame"])
        fps = float(row.get("frame_rate_hz", 50.0))
        crop_seconds = float(row.get("crop_duration_s", row.get("excerpt_seconds", 5.0)))
        n_frames = int(round(crop_seconds * fps))
        spec = read_spectrogram_crop(row["spectrogram_archive"], row["spectrogram_key"],
                                     start, n_frames)
        with torch.inference_mode():
            features = encoder.extract(torch.from_numpy(spec).to(device), fps)
        features.metadata["recording_id"] = row["recording_id"]
        schema = features.schema_version
        key = crop_key(str(row["recording_id"]), start, n_frames, encoder_hash, schema)
        cache_file = cache_root / f"{key}.npz"
        if args.force or not cache_file.exists():
            save_feature_cache(cache_file, features, source_hash=encoder_hash)
        output.append({**row, "feature_cache": str(cache_file), "feature_cache_sha256": sha256(cache_file),
                       "feature_schema": schema, "encoder_sha256": encoder_hash,
                       "feature_context_scope": "crop_local"})
        if (index + 1) % 32 == 0 or index + 1 == len(rows):
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            print(json.dumps({"done": index + 1, "total": len(rows),
                              "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu"}),
                  flush=True)
    out_path = (Path(args.output_manifest).expanduser() if args.output_manifest else
                cache_root / (Path(args.manifest).stem + ".features.jsonl"))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.exists():
        raise FileExistsError(f"refusing to overwrite existing feature manifest: {out_path}")
    out_path.write_text("".join(json.dumps(row) + "\n" for row in output))
    print(json.dumps({"complete": True, "manifest": str(out_path), "cache_root": str(cache_root)}))


if __name__ == "__main__":
    main()

