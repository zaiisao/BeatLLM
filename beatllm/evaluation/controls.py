"""Input-dependence controls that preserve timestamps, layout, and question."""
from __future__ import annotations

from dataclasses import replace
from typing import Mapping

import torch

from ..encoders.base import FeatureStream, MusicalFeatures


def swap_feature_streams(original: MusicalFeatures, donor: MusicalFeatures) -> MusicalFeatures:
    """Replace feature values/times with a same-layout donor excerpt."""
    if original.duration_s != donor.duration_s or original.frame_rate_hz != donor.frame_rate_hz:
        raise ValueError("donor and target excerpts must have identical duration and frame rate")
    if set(original.streams) != set(donor.streams):
        raise ValueError("donor and target feature streams differ")
    swapped = {}
    for name, target in original.streams.items():
        source = donor.streams[name]
        if target.values.shape != source.values.shape or target.times_s.shape != source.times_s.shape:
            raise ValueError(f"donor stream shape mismatch for {name}")
        if not torch.allclose(target.times_s, source.times_s, atol=1e-6, rtol=0):
            raise ValueError(f"donor temporal coordinates differ for {name}")
        if target.valid is not None and source.valid is not None and not torch.equal(target.valid, source.valid):
            raise ValueError(f"donor validity mask differs for {name}")
        swapped[name] = FeatureStream(source.values, target.times_s, target.valid,
                                      name, {**source.metadata, "donor_source": donor.metadata.get("recording_id")})
    return MusicalFeatures(swapped, original.frame_rate_hz, original.duration_s,
                           original.excerpt_start_s, original.schema_version,
                           original.encoder, original.encoder_revision,
                           {**original.metadata, "condition": "donor_swapped"})


def neutralize_features(features: MusicalFeatures,
                        stream_means: Mapping[str, torch.Tensor] | None = None) -> MusicalFeatures:
    """Replace all content values by training-derived neutral values in place.

    Supplying no means yields zero-valued features; callers requiring
    normalization-consistent neutralization must supply training means.
    Coordinates and validity masks are preserved exactly.
    """
    streams = {}
    for name, stream in features.streams.items():
        mean = (stream_means[name].to(stream.values.device, stream.values.dtype)
                if stream_means and name in stream_means else torch.zeros(stream.values.shape[-1],
                                                                           device=stream.values.device,
                                                                           dtype=stream.values.dtype))
        streams[name] = FeatureStream(mean.view(1, 1, -1).expand_as(stream.values).clone(),
                                      stream.times_s, stream.valid, name, stream.metadata)
    return replace(features, streams=streams,
                   metadata={**features.metadata, "condition": "constant_features"})


def counterfactual_pair_summary(original_correct: bool, swapped_correct: bool,
                                swapped_matches_donor: bool, original_matches_original: bool) -> dict[str, bool]:
    return {"both_correct": bool(original_correct and swapped_correct),
            "correct_donor_following": bool(swapped_matches_donor),
            "original_target_retained_after_swap": bool(original_matches_original)}

