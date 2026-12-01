#!/usr/bin/env python3
"""Generate one answer from a saved crop-local feature cache."""
from __future__ import annotations

import argparse
import json

from _common import load_yaml
from beatllm.data.features import load_feature_cache
from beatllm.model import build_model
from beatllm.training.checkpoint import load_checkpoint


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--features", required=True)
    parser.add_argument("--question", required=True)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    args = parser.parse_args()
    cfg = load_yaml(args.config)
    model = build_model(cfg)
    projection = model.semantic_projection
    load_checkpoint(
        args.checkpoint, adapter=model.adapter, strict=True, restore_rng=False,
        extra_modules={"projection": projection} if projection is not None else None,
    )
    model.eval()

    device = model.backbone.embedding_layer.weight.device
    features = load_feature_cache(args.features, device=device)
    result = model.generate(features, args.question, max_new_tokens=args.max_new_tokens)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

