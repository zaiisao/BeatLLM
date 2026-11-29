#!/usr/bin/env python3
"""Validate and filter an explicit, non-test Beat This crop/record manifest."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path

from musicllm.data.datasets import SEALED_CORPORA, read_jsonl


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help="source JSONL manifest (train/dev only)")
    parser.add_argument("--output", required=True)
    parser.add_argument("--overwrite", action="store_true",
                        help="replace an existing derived manifest (default: refuse)")
    parser.add_argument("--split", action="append", choices=("train", "development"), required=True)
    parser.add_argument("--corpus", action="append", help="optional corpus whitelist")
    parser.add_argument("--fold", type=int, action="append", help="optional fold whitelist")
    args = parser.parse_args()
    rows = read_jsonl(args.input)
    kept = []
    for row in rows:
        corpus = str(row.get("corpus", "")).lower()
        split = str(row.get("split", "")).lower()
        if corpus in SEALED_CORPORA:
            raise RuntimeError("refusing a manifest containing sealed GTZAN records")
        if split not in args.split:
            continue
        if args.corpus and corpus not in {x.lower() for x in args.corpus}:
            continue
        if args.fold and int(row.get("fold", -1)) not in args.fold:
            continue
        if "recording_id" not in row or "duration_s" not in row:
            raise ValueError("each retained manifest row needs recording_id and duration_s")
        kept.append(row)
    ids = [r["recording_id"] for r in kept]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate recording IDs in output split")
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists() and not args.overwrite:
        raise FileExistsError(f"refusing to overwrite existing manifest: {out}")
    out.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in kept))
    print(json.dumps({"n_rows": len(kept), "by_corpus": dict(Counter(r["corpus"] for r in kept)),
                      "by_split": dict(Counter(r["split"] for r in kept)), "output": str(out)}, indent=2))


if __name__ == "__main__":
    main()

