from __future__ import annotations

from musicllm.evaluation.metrics import event_metrics, match_events_frames, tolerance_frames
from musicllm.evaluation.parsing import parse_joint_events, parse_timestamp_list
from musicllm.evaluation.controls import swap_feature_streams
from musicllm.evaluation.runner import summarize_rows


def test_integer_tolerance_boundaries_and_false_positives():
    assert tolerance_frames(20, 50) == 1
    assert tolerance_frames(50, 50) == 2
    score = match_events_frames([10, 20], [11, 40], 1)
    assert score.matches == 1
    assert score.precision == 0.5
    assert score.recall == 0.5
    assert score.f1 == 0.5


def test_empty_and_duplicate_event_fixtures():
    assert event_metrics([], [], frame_rate_hz=50)[20].f1 == 1
    score = match_events_frames([10], [], 2)
    assert score.matches == 0 and score.recall == 0
    recovered = parse_timestamp_list("0.20, 0.20, 6.00", duration_s=5, eos=True)
    assert recovered.recoverable_frames == (10,)
    assert recovered.duplicate_frames == (10,)
    assert recovered.out_of_range_frames == (300,)
    assert not recovered.strict_valid


def test_strict_recoverable_and_truncated_timestamp_cases():
    valid = parse_timestamp_list("0.00, 0.50, 1.00", duration_s=5, eos=True)
    assert valid.strict_valid and valid.recoverable_frames == (0, 25, 50)
    partial = parse_timestamp_list("0.00, 0.50, 1.", duration_s=5, eos=False)
    assert partial.recoverable_frames == (0, 25)
    assert partial.truncated and partial.malformed and not partial.strict_valid
    empty = parse_timestamp_list("NONE", duration_s=5, eos=True)
    assert empty.strict_valid and empty.recoverable_frames == ()
    incomplete_empty = parse_timestamp_list("NONE", duration_s=5, eos=False)
    assert not incomplete_empty.strict_valid


def test_joint_event_parser_and_inclusion():
    parsed = parse_joint_events("0.20: DB\n0.70: B\n1.20: B", duration_s=5, eos=True)
    assert parsed.strict_valid
    assert parsed.recoverable_beats == (10, 35, 60)
    assert parsed.recoverable_downbeats == (10,)
    bad = parse_joint_events("0.20: DB\n6.00: B\n", duration_s=5, eos=False)
    assert bad.truncated and not bad.strict_valid
    assert bad.out_of_range == (300,)


def test_donor_swap_changes_values_and_preserves_target_coordinates(tiny_features):
    import dataclasses
    import torch
    donor = dataclasses.replace(tiny_features, metadata={"recording_id": "donor"},
                                streams={name: dataclasses.replace(stream,
                                    values=stream.values + 1.0)
                                         for name, stream in tiny_features.streams.items()})
    swapped = swap_feature_streams(tiny_features, donor)
    for name, stream in swapped.streams.items():
        assert torch.equal(stream.values, donor.streams[name].values)
        assert torch.equal(stream.times_s, tiny_features.streams[name].times_s)
        assert stream.metadata["donor_source"] == "donor"

    shifted = dataclasses.replace(donor, streams={
        **donor.streams,
        "grid": dataclasses.replace(donor.streams["grid"],
                                    times_s=donor.streams["grid"].times_s + 0.01)})
    import pytest
    with pytest.raises(ValueError, match="coordinates differ"):
        swap_feature_streams(tiny_features, shifted)


def test_summary_includes_strict_recoverable_and_balanced_answer_details():
    def score(f1):
        return {"precision": f1, "recall": f1, "f1": f1,
                "timing_errors_frames": [1]}
    event_row = {"recording_id": "e1", "corpus": "asap", "task": "beat_list",
                 "strict_valid": False, "eos": False, "truncated": True,
                 "input_tokens": 30, "generation_tokens": 5,
                 "scores": {"beat": {str(ms): score(0.5) for ms in (20, 50, 70)}},
                 "strict_scores": {"beat": {str(ms): score(0.0) for ms in (20, 50, 70)}},
                 "target_beats": [1, 3], "predicted_beats": [2]}
    qa_row = {"recording_id": "q1", "corpus": "asap", "task": "meter",
              "strict_valid": True, "eos": True, "truncated": False,
              "input_tokens": 20, "generation_tokens": 2,
              "expected_answer": "3", "predicted_answer": "4",
              "class_labels": ["3", "4"], "answer_correct": False, "scores": {}}
    summary = summarize_rows([event_row, qa_row])
    assert summary["by_task"]["beat_list"]["beat"]["50"]["f1"] == 0.5
    assert summary["by_task"]["beat_list"]["beat"]["strict"]["50"]["f1"] == 0.0
    assert summary["by_task"]["meter"]["answer_macro_accuracy"] == 0.0
    assert summary["by_task"]["meter"]["answer_confusion_matrix"]["counts"]["3"]["4"] == 1

