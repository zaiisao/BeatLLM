"""Versioned external NPZ feature caches and crop-local coordinates."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Mapping

import numpy as np
import torch
from torch import Tensor

from ..encoders.base import FeatureStream, MusicalFeatures


def crop_key(recording_id: str, start_frame: int, duration_frames: int,
             encoder_hash: str, schema_version: str) -> str:
    payload = f"{recording_id}\0{start_frame}\0{duration_frames}\0{encoder_hash}\0{schema_version}"
    return hashlib.sha256(payload.encode()).hexdigest()


def save_feature_cache(path: str | Path, features: MusicalFeatures,
                       *, source_hash: str | None = None) -> None:
    """Write arrays and a small JSON metadata member outside Git."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {}
    safe_metadata = {key: value for key, value in features.metadata.items()
                     if isinstance(value, (str, int, float, bool, type(None)))}
    info = {"schema_version": features.schema_version, "frame_rate_hz": features.frame_rate_hz,
            "duration_s": features.duration_s, "excerpt_start_s": features.excerpt_start_s,
            "encoder": features.encoder, "encoder_revision": features.encoder_revision,
            "source_hash": source_hash, "metadata": safe_metadata, "streams": {}}
    for name, stream in features.streams.items():
        stream.validate()
        payload[f"{name}__values"] = stream.values.detach().cpu().numpy()
        payload[f"{name}__times_s"] = stream.times_s.detach().cpu().numpy()
        if stream.valid is not None:
            payload[f"{name}__valid"] = stream.valid.detach().cpu().numpy().astype(np.uint8)
        info["streams"][name] = {"metadata": stream.metadata,
                                 "has_valid": stream.valid is not None}
    payload["__metadata_json"] = np.asarray(json.dumps(info, sort_keys=True))
    np.savez_compressed(path, **payload)


def load_feature_cache(path: str | Path, *, expected_schema: str | None = None,
                       device: str | torch.device = "cpu") -> MusicalFeatures:
    with np.load(Path(path), allow_pickle=False) as archive:
        info = json.loads(str(archive["__metadata_json"].item()))
        if expected_schema is not None and info["schema_version"] != expected_schema:
            raise ValueError(f"cache schema {info['schema_version']} != expected {expected_schema}")
        streams = {}
        for name, spec in info["streams"].items():
            values = torch.as_tensor(np.array(archive[f"{name}__values"], copy=True), device=device)
            times = torch.as_tensor(np.array(archive[f"{name}__times_s"], copy=True), device=device)
            valid = (torch.as_tensor(np.array(archive[f"{name}__valid"], copy=True), device=device).bool()
                     if spec["has_valid"] else None)
            streams[name] = FeatureStream(values, times, valid, name, spec.get("metadata", {}))
        features = MusicalFeatures(streams, info["frame_rate_hz"], info["duration_s"],
                                   info["excerpt_start_s"], info["schema_version"],
                                   info["encoder"], info["encoder_revision"],
                                   {**info.get("metadata", {}), "source_hash": info.get("source_hash")})
    features.validate()
    return features


def load_legacy_explicit_anchor_cache(path: str | Path, *, duration_s: float,
                                     feature_version: str,
                                     context_scope: str,
                                     recording_id: str | None = None,
                                     device: str | torch.device = "cpu") -> MusicalFeatures:
    """Load the historical flat NPZ crop format with explicit provenance.

    Legacy feature files omit schema metadata and validity arrays. They may be
    loaded only when the caller identifies their V1/V2 source and confirms the
    features were extracted on the crop itself. Full-recording features cannot
    be relabeled crop-local because their bidirectional context would leak.
    """
    if feature_version not in {"v1", "v2"}:
        raise ValueError("legacy cache requires an explicit feature_version ('v1' or 'v2')")
    if context_scope != "crop_local":
        raise ValueError("legacy full-context features cannot enter canonical crop-local inference")
    path = Path(path)
    keys = {"transformer": "transformer", "grid": "grid", "subgrid": "subgrid"}
    time_keys = {"transformer": "transformer_times", "grid": "grid_times",
                 "subgrid": "subgrid_times"}
    streams = {}
    with np.load(path, allow_pickle=False) as archive:
        missing = (set(keys.values()) | set(time_keys.values())) - set(archive.files)
        if missing:
            raise ValueError(f"legacy feature cache lacks required arrays: {sorted(missing)}")
        for name in keys:
            values = torch.as_tensor(np.array(archive[keys[name]], copy=True), device=device)
            times = torch.as_tensor(np.array(archive[time_keys[name]], copy=True), device=device)
            if values.ndim == 2:
                values = values.unsqueeze(0)
            if times.ndim == 2 and times.shape[0] == 1:
                times = times[0]
            if values.ndim != 3 or times.ndim != 1 or len(times) != values.shape[1]:
                raise ValueError(f"malformed legacy {name} arrays: values={tuple(values.shape)}, times={tuple(times.shape)}")
            streams[name] = FeatureStream(values, times, name=name,
                                          metadata={"legacy_cache": True})
    subgrid = streams["subgrid"]
    streams["subgrid"] = FeatureStream(subgrid.values, subgrid.times_s,
                                        torch.ones(subgrid.values.shape[:2], dtype=torch.bool,
                                                   device=subgrid.values.device),
                                        "subgrid", subgrid.metadata)
    features = MusicalFeatures(streams, 50.0, float(duration_s), schema_version=f"legacy.explicit_anchor.{feature_version}",
                               encoder="explore_this", metadata={
                                   "context_scope": "crop_local", "recording_id": recording_id,
                                   "feature_version": feature_version, "legacy_cache": True})
    features.validate()
    return features


def crop_features(features: MusicalFeatures, start_s: float, duration_s: float,
                  *, allow_full_context: bool = False) -> MusicalFeatures:
    """Crop all streams and reset times to zero; refuse potentially leaky crops.

    A bidirectional Transformer evaluated on a full recording can expose
    outside-crop context even after its output rows are sliced. By default,
    only an input explicitly marked `context_scope='crop_local'` may be sliced.
    Set `allow_full_context=True` only for a named historical reproduction.
    """
    if start_s < 0 or duration_s <= 0 or start_s + duration_s > features.duration_s + 1e-6:
        raise ValueError("crop interval is outside feature duration")
    scope = features.metadata.get("context_scope")
    if scope != "crop_local" and not allow_full_context:
        raise ValueError("cannot crop full-context features without explicit legacy override")
    streams = {}
    for name, stream in features.streams.items():
        times = stream.times_s if stream.times_s.ndim == 2 else stream.times_s[None].expand(stream.values.shape[0], -1)
        masks = stream.valid if stream.valid is not None else torch.ones_like(times, dtype=torch.bool)
        keep = masks & (times >= start_s) & (times < start_s + duration_s)
        if not torch.equal(keep, keep[:1].expand_as(keep)):
            raise ValueError("batched feature crops need identical temporal masks")
        indices = torch.nonzero(keep[0], as_tuple=False).flatten()
        values = stream.values[:, indices]
        cropped_times = times[:, indices] - start_s
        cropped_valid = masks[:, indices]
        streams[name] = FeatureStream(values, cropped_times, cropped_valid, name,
                                      {**stream.metadata, "crop_start_s": start_s})
    out = MusicalFeatures(streams, features.frame_rate_hz, duration_s, 0.0,
                          features.schema_version, features.encoder,
                          features.encoder_revision,
                          {**features.metadata, "crop_start_s": start_s,
                           "context_scope": "crop_local" if scope == "crop_local" else "legacy_full_context"})
    out.validate()
    return out


def read_spectrogram_crop(archive_path: str | Path, member: str, start_frame: int,
                          n_frames: int, expected_bins: int = 128) -> np.ndarray:
    """Read a crop from a `.npy` file or a Beat This zip archive member."""
    path = Path(archive_path)
    if path.suffix == ".npy":
        array = np.load(path, mmap_mode="r", allow_pickle=False)
        crop = np.asarray(array[start_frame:start_frame + n_frames])
    else:
        import zipfile
        with zipfile.ZipFile(path) as archive:
            info = archive.getinfo(member)
            with archive.open(info) as stream:
                version = np.lib.format.read_magic(stream)
                if version == (1, 0):
                    shape, fortran, dtype = np.lib.format.read_array_header_1_0(stream)
                else:
                    shape, fortran, dtype = np.lib.format.read_array_header_2_0(stream)
                offset = stream.tell()
                if len(shape) != 2 or shape[1] != expected_bins:
                    raise ValueError(f"expected [frames,{expected_bins}], got {shape}")
                if info.compress_type == zipfile.ZIP_STORED:
                    stream.seek(offset + start_frame * shape[1] * dtype.itemsize)
                    raw = stream.read(n_frames * shape[1] * dtype.itemsize)
                    crop = np.frombuffer(raw, dtype=dtype).reshape(-1, shape[1]).copy()
                else:
                    stream.seek(0)
                    full = np.lib.format.read_array(stream, allow_pickle=False)
                    crop = np.asarray(full[start_frame:start_frame + n_frames])
    if crop.ndim != 2 or crop.shape != (n_frames, expected_bins):
        raise ValueError(f"short or malformed spectrogram crop {crop.shape}")
    return crop.astype(np.float32, copy=False)

