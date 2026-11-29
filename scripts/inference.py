#!/usr/bin/env python3
"""Generate one answer from a saved crop-local feature cache."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from _common import load_yaml
from musicllm.adapters.multistream import FullResolutionRhythmAdapter
from musicllm.backbones.qwen import load_qwen
from musicllm.data.features import load_feature_cache
from musicllm.model import MusicLLM
from musicllm.representations.temporal import AnchorConfig
from musicllm.training.checkpoint import load_checkpoint


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--features", required=True)
    parser.add_argument("--question", required=True)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    args = parser.parse_args()
    cfg = load_yaml(args.config)
    model_cfg = cfg["model"]
    backbone = load_qwen(model_cfg["backbone"], model_cfg.get("backbone_revision"),
                         model_cfg.get("dtype", "bfloat16"), model_cfg.get("device_map", "auto"),
                         local_files_only=bool(model_cfg.get("local_files_only", False)))
    device = backbone.embedding_layer.weight.device
    ac = cfg.get("adapter", {})
    adapter = FullResolutionRhythmAdapter(int(ac.get("transformer_dim", 1024)),
                                          int(ac.get("grid_dim", 101)),
                                          int(ac.get("subgrid_dim", 536)),
                                          int(backbone.model.config.text_config.hidden_size),
                                          int(ac.get("width", 256)), int(ac.get("heads", 8)),
                                          int(ac.get("layers", 2))).to(device)
    load_checkpoint(args.checkpoint, adapter=adapter, strict=True, restore_rng=False)
    rc = cfg.get("representation", {})
    model = MusicLLM(adapter, backbone, AnchorConfig(float(rc.get("frame_rate_hz", 50)),
                          float(rc.get("excerpt_seconds", 5)), int(rc.get("timestamp_decimals", 2)),
                          rc.get("coordinate_version", "v2_crop_relative")))
    features = load_feature_cache(args.features, device=device)
    result = model.generate(features, args.question, max_new_tokens=args.max_new_tokens)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

