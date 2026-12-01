#!/usr/bin/env python3
"""Evaluate a saved adapter and write raw predictions plus aggregate metrics."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from _common import load_yaml, write_jsonl
from beatllm.data.datasets import read_jsonl
from beatllm.evaluation.runner import evaluate_rows, summarize_rows
from beatllm.model import build_model
from beatllm.training.checkpoint import load_checkpoint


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
    model = build_model(cfg)
    projection = model.semantic_projection
    load_checkpoint(
        args.checkpoint, adapter=model.adapter, strict=True, restore_rng=False,
        extra_modules={"projection": projection} if projection is not None else None,
    )
    model.eval()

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

