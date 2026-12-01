"""Load a manifest row using its declared feature-cache format."""

from pathlib import Path

import torch

from .features import load_feature_cache, load_legacy_explicit_anchor_cache


def load_features_for_row(row: dict, cache_root: str | Path | None = None,
                          device: torch.device | str = "cpu"):
    path = Path(row["feature_cache"])
    if not path.is_absolute() and cache_root is not None:
        path = Path(cache_root) / path
    if row.get("feature_cache_format") == "legacy_explicit_anchor_npz":
        required = ("feature_version", "feature_context_scope", "crop_duration_s")
        missing = [key for key in required if row.get(key) is None]
        if missing:
            raise ValueError(f"legacy cache manifest row must declare {missing}")
        return load_legacy_explicit_anchor_cache(
            path, duration_s=float(row["crop_duration_s"]),
            feature_version=str(row["feature_version"]),
            context_scope=str(row["feature_context_scope"]),
            recording_id=str(row.get("recording_id", "unknown")), device=device)
    return load_feature_cache(path, device=device)
