#!/usr/bin/env python3
"""Evaluate a saved adapter and write raw predictions plus aggregate metrics."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from _common import load_yaml, write_jsonl
from musicllm.adapters.multistream import FullResolutionRhythmAdapter
from musicllm.backbones.qwen import load_qwen
from musicllm.data.datasets import read_jsonl
from musicllm.evaluation.runner import evaluate_rows, summarize_rows
from musicllm.model import MusicLLM
from musicllm.representations.semantic import NumericProbabilityProjection
from musicllm.representations.temporal import AnchorConfig
from musicllm.training.checkpoint import load_checkpoint


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--manifest", help="override config development manifest")
    parser.add_argument("--output", help="override raw response path")
    args = parser.parse_args()
    cfg = load_yaml(args.config)
    manifest = Path(args.manifest or cfg["data"]["development_manifest"]).expanduser()
    rows = read_jsonl(manifest)
    if any(row.get("split") != "development" for row in rows):
        raise RuntimeError("evaluation manifest must contain development rows only")
    if any(row.get("corpus", "").lower() == "gtzan" for row in rows):
        raise RuntimeError("evaluation refuses sealed GTZAN")
    model_cfg = cfg["model"]
    backbone = load_qwen(model_cfg["backbone"], model_cfg.get("backbone_revision"),
                         model_cfg.get("dtype", "bfloat16"), model_cfg.get("device_map", "auto"),
                         local_files_only=bool(model_cfg.get("local_files_only", False)))
    device = backbone.embedding_layer.weight.device
    ac = cfg.get("adapter", {})
    adapter = FullResolutionRhythmAdapter(int(ac.get("transformer_dim", 1024)),
                                          int(ac.get("grid_dim", 101)), int(ac.get("subgrid_dim", 536)),
                                          int(backbone.model.config.text_config.hidden_size),
                                          int(ac.get("width", 256)), int(ac.get("heads", 8)),
                                          int(ac.get("layers", 2))).to(device)
    semantic_mode = cfg.get("representation", {}).get("semantic", "none")
    projection = NumericProbabilityProjection(int(backbone.model.config.text_config.hidden_size),
                                              device=device, dtype=torch.float32) if semantic_mode == "numeric" else None
    load_checkpoint(args.checkpoint, adapter=adapter, strict=True, restore_rng=False,
                    extra_modules={"projection": projection} if projection is not None else None)
    rc = cfg.get("representation", {})
    model = MusicLLM(adapter, backbone, AnchorConfig(float(rc.get("frame_rate_hz", 50)),
                          float(rc.get("excerpt_seconds", 5)), int(rc.get("timestamp_decimals", 2)),
                          rc.get("coordinate_version", "v2_crop_relative")),
                     semantic_mode=semantic_mode, semantic_projection=projection)
    output = evaluate_rows(model, rows, cache_root=cfg["data"].get("cache_root"),
                           max_new_tokens=int(cfg.get("evaluation", {}).get("max_new_tokens", 256)),
                           enable_thinking=bool(cfg.get("evaluation", {}).get("enable_thinking", False)))
    raw_path = Path(args.output or cfg["paths"]["evaluation_raw_jsonl"]).expanduser()
    write_jsonl(raw_path, output)
    summary = summarize_rows(output)
    summary["raw_predictions"] = str(raw_path)
    summary["evaluation_manifest"] = str(manifest)
    raw_path.with_suffix(".summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

