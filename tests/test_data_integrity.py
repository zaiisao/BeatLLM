from __future__ import annotations

import json
import zipfile

import numpy as np
import pytest

from musicllm.data.annotations import parse_annotation_file
from musicllm.data.datasets import assert_recording_split_isolation, records_from_rows
from musicllm.data.features import (load_feature_cache, load_legacy_explicit_anchor_cache,
                                    read_spectrogram_crop, save_feature_cache)
from musicllm.data.sampling import ManifestExampleSampler
from musicllm.tasks.beat import excerpt_events


def test_annotation_parse_does_not_infer_downbeats(tmp_path):
    path = tmp_path / "beats.txt"
    path.write_text("0.10\n0.60\n1.10\n")
    parsed = parse_annotation_file(path)
    assert parsed.beat_times_s == (0.1, 0.6, 1.1)
    assert parsed.positions is None
    assert not parsed.downbeats_available


def test_downbeat_position_is_preserved_and_crop_relative(tmp_path):
    path = tmp_path / "beats_positions.txt"
    path.write_text("0.10 1\n0.60 2\n1.10 3\n")
    parsed = parse_annotation_file(path)
    events = excerpt_events(parsed.beat_times_s, 0.5, 1.0, 50, parsed.positions)
    assert [(e.frame, e.downbeat) for e in events] == [(5, False), (30, False)]


def test_split_isolation_and_sealed_corpus_rejection():
    train = records_from_rows([{"recording_id": "a", "corpus": "asap", "split": "train", "duration_s": 10}],
                              allowed_splits={"train"})
    dev = records_from_rows([{"recording_id": "b", "corpus": "ballroom", "split": "development", "duration_s": 10}],
                            allowed_splits={"development"})
    assert_recording_split_isolation(train, dev)
    with pytest.raises(ValueError, match="GTZAN"):
        records_from_rows([{"recording_id": "x", "corpus": "gtzan", "split": "test", "duration_s": 3}],
                          allowed_splits={"test"})
    with pytest.raises(ValueError, match="appears in partitions"):
        assert_recording_split_isolation(train, train)


def test_deterministic_manifest_sampler_state():
    rows = [
        {"recording_id": f"a{i}", "corpus": "asap", "task": "beat_list", "start_frame": i}
        for i in range(3)
    ]
    s1 = ManifestExampleSampler(rows, seed=7)
    first = s1.sample()
    state = s1.state_dict()
    expected = s1.sample()
    s2 = ManifestExampleSampler(rows, seed=999)
    s2.load_state_dict(state)
    assert s2.sample() == expected
    assert first["recording_id"] in s1.seen_recordings


def test_uncompressed_zip_spectrogram_slice(tmp_path):
    array = np.arange(20 * 128, dtype=np.float32).reshape(20, 128)
    member_file = tmp_path / "member.npy"
    np.save(member_file, array)
    archive_path = tmp_path / "specs.zip"
    with zipfile.ZipFile(archive_path, "w", compression=zipfile.ZIP_STORED) as archive:
        archive.write(member_file, "record.npy")
    crop = read_spectrogram_crop(archive_path, "record.npy", 4, 3)
    assert np.array_equal(crop, array[4:7])


def test_feature_cache_roundtrip_preserves_coordinates_masks_and_provenance(tmp_path, tiny_features):
    path = tmp_path / "features.npz"
    save_feature_cache(path, tiny_features, source_hash="source-fixture")
    loaded = load_feature_cache(path, expected_schema="fixture.v1")
    assert loaded.encoder == tiny_features.encoder
    assert loaded.metadata["source_hash"] == "source-fixture"
    for name in tiny_features.streams:
        assert np.array_equal(loaded.streams[name].times_s.numpy(),
                              tiny_features.streams[name].times_s.numpy())
        assert np.array_equal(loaded.streams[name].values.numpy(),
                              tiny_features.streams[name].values.numpy())
        if tiny_features.streams[name].valid is not None:
            assert np.array_equal(loaded.streams[name].valid.numpy(),
                                  tiny_features.streams[name].valid.numpy())


def test_legacy_cache_requires_explicit_crop_and_feature_version(tmp_path):
    path = tmp_path / "legacy.npz"
    np.savez(path, transformer=np.zeros((250, 1024), np.float16),
             grid=np.zeros((5, 101), np.float16), subgrid=np.zeros((4, 536), np.float16),
             transformer_times=np.arange(250) / 50,
             grid_times=np.arange(5, dtype=np.float32),
             subgrid_times=np.arange(4, dtype=np.float32) / 50)
    features = load_legacy_explicit_anchor_cache(path, duration_s=5,
                                                 feature_version="v2",
                                                 context_scope="crop_local")
    assert features.schema_version == "legacy.explicit_anchor.v2"
    assert features.streams["subgrid"].valid.all()
    with pytest.raises(ValueError, match="full-context"):
        load_legacy_explicit_anchor_cache(path, duration_s=5,
                                          feature_version="v2",
                                          context_scope="full_recording")

