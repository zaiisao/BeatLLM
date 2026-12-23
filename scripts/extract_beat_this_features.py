#!/usr/bin/env python3
"""Extract frozen Beat This! parent-context features for a JSONL crop manifest.

Rows with ``source_duration_s`` are encoded over that full parent excerpt and
retain ``window_start_s`` for later five-second slicing, matching the current
parent-encoded/local-window Explore This training protocol.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from beatllm.encoders.beat_this import BeatThisFeatureEncoder, load_beat_this


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def read_key(archive, key: str):
    if key in archive:
        return archive[key]
    if key.endswith(".npy") and key[:-4] in archive:
        return archive[key[:-4]]
    raise KeyError(f"spectrogram key not found: {key}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--source-root", type=Path, default=Path("/home/sogang/jaehoon/beat_this"))
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--output-manifest", type=Path, required=True)
    p.add_argument("--device", default="cuda")
    a = p.parse_args()

    device = torch.device(a.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable; refusing CPU fallback")
    checkpoint = a.checkpoint.resolve()
    checkpoint_hash = sha256(checkpoint)
    input_manifest_hash = sha256(a.manifest)
    if a.output_manifest.exists():
        try:
            existing = [json.loads(line) for line in a.output_manifest.read_text().splitlines() if line.strip()]
            expected = [json.loads(line) for line in a.manifest.read_text().splitlines() if line.strip()]
            valid = len(existing) == len(expected) and all(
                old.get("example_id", old.get("index")) == new.get("example_id", new.get("index"))
                and old.get("beat_this_encoder_sha256") == checkpoint_hash
                and old.get("beat_this_input_manifest_sha256") == input_manifest_hash
                and Path(old.get("beat_this_feature_cache", "")).is_file()
                for old, new in zip(existing, expected)
            )
        except Exception:
            valid = False
        if valid:
            print(json.dumps({"complete": True, "manifest": str(a.output_manifest.resolve()),
                              "checkpoint_sha256": checkpoint_hash, "rows": len(existing),
                              "reused": True}))
            return
        a.output_manifest.rename(a.output_manifest.with_name(
            a.output_manifest.name + f".invalid_{int(time.time())}"))
    model = load_beat_this(checkpoint, a.source_root, device)
    encoder = BeatThisFeatureEncoder(model)
    rows = [json.loads(line) for line in a.manifest.read_text().splitlines() if line.strip()]
    if not rows:
        raise ValueError("manifest is empty")
    if any(r.get("corpus", "").lower() == "gtzan" for r in rows):
        raise RuntimeError("refusing sealed GTZAN manifest rows")

    a.cache.mkdir(parents=True, exist_ok=True)
    archive_paths = sorted({str(Path(r["spectrogram_archive"])) for r in rows})
    archives = {path: np.load(path, allow_pickle=False) for path in archive_paths}
    outputs = []
    try:
        for i, row in enumerate(rows, 1):
            fps = float(row.get("frame_rate_hz", 50.0))
            if fps != 50.0:
                raise ValueError(f"Beat This native 50-Hz input required, got {fps}")
            duration = float(row.get("source_duration_s", row.get("crop_duration_s", row["duration_s"])))
            n_frames = round(duration * 50)
            if abs(duration * 50 - n_frames) > 1e-6:
                raise ValueError(f"duration does not map to integer native frames: {duration}")
            window_start = float(row.get("window_start_s", 0.0))
            window_offset = round(window_start * 50)
            # The current shared manifest's start_frame identifies the local
            # five-second window. Reconstruct the parent crop start so the
            # encoder has the same context as the Explore This cached parent.
            start = int(row["start_frame"]) - window_offset
            if start < 0:
                raise ValueError(f"negative parent crop start for {row['example_id']}")
            archive = archives[str(Path(row["spectrogram_archive"]))]
            spectrogram = read_key(archive, row["spectrogram_key"])
            if spectrogram.ndim != 2 or spectrogram.shape[1] != 128:
                raise ValueError(f"unexpected spectrogram shape {spectrogram.shape}")
            if start < 0 or start + n_frames > spectrogram.shape[0]:
                raise ValueError(f"crop out of bounds for {row['recording_id']}")

            identity = "|".join((str(row["recording_id"]), str(start), str(n_frames), checkpoint_hash,
                                 "beat_this_hidden_logits_v1"))
            key = hashlib.sha256(identity.encode()).hexdigest()
            dest = a.cache / f"{key}.npz"
            if not dest.exists():
                spec = torch.from_numpy(np.array(spectrogram[start:start + n_frames], copy=True)).to(device)
                features = encoder.from_spectrogram(spec, duration, recording_id=row["recording_id"])
                hidden = features.streams["beat_this_hidden"].values[0].cpu().numpy().astype(np.float16)
                logits = features.streams["beat_this_logits"].values[0].cpu().numpy().astype(np.float16)
                times = features.streams["beat_this_hidden"].times_s.cpu().numpy().astype(np.float32)
                tmp = dest.with_suffix(".npz.tmp")
                with tmp.open("wb") as f:
                    np.savez(f, hidden=hidden, logits=logits, times_s=times,
                             duration_s=np.float32(duration), checkpoint_sha256=checkpoint_hash)
                tmp.replace(dest)
            else:
                with np.load(dest, allow_pickle=False) as cached:
                    if str(cached["checkpoint_sha256"].item()) != checkpoint_hash:
                        raise RuntimeError(f"checkpoint mismatch in cache {dest}")
                    if cached["hidden"].shape[0] != n_frames or cached["logits"].shape != (n_frames, 2):
                        raise RuntimeError(f"shape mismatch in cache {dest}")
            outputs.append({**row, "beat_this_feature_cache": str(dest.resolve()),
                            "beat_this_parent_start_frame": start,
                            "beat_this_feature_cache_sha256": sha256(dest),
                            "beat_this_encoder_sha256": checkpoint_hash,
                            "beat_this_input_manifest_sha256": input_manifest_hash,
                            "beat_this_feature_context_scope": "parent_encoded_then_local"})
            if i % 32 == 0 or i == len(rows):
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                print(json.dumps({"done": i, "total": len(rows),
                                  "device": str(next(model.parameters()).device)}), flush=True)
    finally:
        for archive in archives.values():
            archive.close()

    a.output_manifest.parent.mkdir(parents=True, exist_ok=True)
    tmp = a.output_manifest.with_name(a.output_manifest.name + ".tmp")
    tmp.write_text("".join(json.dumps(row) + "\n" for row in outputs))
    tmp.replace(a.output_manifest)
    print(json.dumps({"complete": True, "manifest": str(a.output_manifest.resolve()),
                      "checkpoint_sha256": checkpoint_hash, "rows": len(outputs)}))


if __name__ == "__main__":
    main()
