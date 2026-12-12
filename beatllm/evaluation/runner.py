"""Shared greedy evaluation runner; raw responses remain separate from metrics."""
from __future__ import annotations

from collections import Counter, defaultdict
from pathlib import Path
import re
from typing import Any, Sequence

import numpy as np
import torch

from ..data.datasets import SEALED_CORPORA, model_input_row
from ..data.features import load_features_for_row
from ..evaluation.metrics import event_metrics
from ..evaluation.parsing import parse_joint_events, parse_timestamp_list
from ..tasks import BeatEvent
from ..tasks import question_for


@torch.inference_mode()
def evaluate_rows(model, rows: Sequence[dict], *, cache_root: str | Path | None = None,
                  max_new_tokens: int = 256, enable_thinking: bool = False,
                  condition: str = "actual",
                  donor_features_by_recording: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    """Evaluate preselected rows without consulting labels during generation."""
    outputs = []
    model_device = next(model.adapter.parameters()).device
    for row in rows:
        if row.get("corpus", "").lower() in SEALED_CORPORA:
            raise RuntimeError("evaluation refuses sealed GTZAN rows")
        if row.get("split") != "development":
            raise RuntimeError("evaluation runner accepts development rows only")
        input_row = model_input_row(row)
        features = load_features_for_row(input_row, cache_root=cache_root, device=model_device)
        donor = None
        if condition == "donor":
            donor = (donor_features_by_recording or {}).get(str(row["recording_id"]))
            if donor is None:
                raise ValueError(f"donor condition lacks donor features for {row['recording_id']}")
        task = str(row.get("task", "beat_list"))
        question = str(input_row.get("question") or input_row.get("instruction") or question_for(task))
        generated = model.generate(features, question, max_new_tokens=max_new_tokens,
                                   enable_thinking=enable_thinking, condition=condition,
                                   donor_features=donor)
        frame_rate = features.frame_rate_hz
        target_frames = row.get("target_frames")
        if task not in {"beat_list", "downbeat_list", "joint_list"}:
            expected = row.get("semantic_target", row.get("target_response",
                                 row.get("target_text", row.get("target"))))
            if expected is None:
                raise ValueError(f"QA row {row['recording_id']} lacks target answer")
            def normalize(value):
                return re.sub(r"\s+", " ", str(value).strip().casefold()).rstrip(" .,:;\n")
            prediction = normalize(generated["text"])
            aliases = row.get("answer_aliases", {})
            prediction = aliases.get(prediction, prediction)
            expected = normalize(expected)
            labels = sorted(set(str(x) for x in row.get("class_labels", [])) | {expected})
            outputs.append({"recording_id": row["recording_id"], "corpus": row["corpus"],
                            "split": row["split"], "task": task, "condition": condition,
                            "question": question, "raw_response": generated["raw_text"],
                            "response": generated["text"], "raw_token_ids": generated["raw_token_ids"],
                            "eos": generated["eos"], "truncated": generated["truncated"],
                            "generation_tokens": generated["generated_tokens"],
                            "input_tokens": generated["input_tokens"],
                            "expected_answer": expected, "predicted_answer": prediction,
                            "class_labels": labels,
                            "answer_correct": prediction == expected,
                            "strict_valid": bool(generated["eos"]), "malformed": False,
                            "scores": {}})
            continue
        target_down = row.get("target_downbeat_frames")
        positions = row.get("beat_values", row.get("beat_positions"))
        if target_frames is None:
            raise ValueError(f"development row {row['recording_id']} must contain crop-relative target_frames")
        target_beats = [int(x) for x in target_frames]
        downbeat_available = target_down is not None or positions is not None
        if target_down is not None:
            target_downbeats = [int(x) for x in target_down]
        elif positions is not None:
            target_downbeats = [int(frame) for frame, position in zip(target_beats, positions)
                                if int(position) == 1]
        else:
            target_downbeats = None
        if task == "joint_list":
            parsed = parse_joint_events(generated["text"], duration_s=features.duration_s,
                                        frame_rate_hz=frame_rate, eos=generated["eos"])
            predicted_beats = list(parsed.recoverable_beats)
            predicted_downbeats = list(parsed.recoverable_downbeats)
            strict_valid, malformed = parsed.strict_valid, parsed.malformed
            out_of_range = list(parsed.out_of_range)
        else:
            parsed = parse_timestamp_list(generated["text"], duration_s=features.duration_s,
                                          frame_rate_hz=frame_rate, eos=generated["eos"])
            predicted_beats = list(parsed.recoverable_frames) if task == "beat_list" else []
            predicted_downbeats = list(parsed.recoverable_frames) if task == "downbeat_list" else []
            strict_valid, malformed = parsed.strict_valid, parsed.malformed
            out_of_range = list(parsed.out_of_range_frames)
        scores, strict_scores = {}, {}
        if task in {"beat_list", "joint_list"}:
            strict_beats = predicted_beats if strict_valid else []
            scores["beat"] = {str(ms): score.__dict__ for ms, score in
                              event_metrics(target_beats, predicted_beats,
                                            frame_rate_hz=frame_rate).items()}
            strict_scores["beat"] = {str(ms): score.__dict__ for ms, score in
                                     event_metrics(target_beats, strict_beats,
                                                   frame_rate_hz=frame_rate).items()}
        if task in {"downbeat_list", "joint_list"}:
            if not downbeat_available:
                raise ValueError(f"downbeat annotations unavailable for {row['recording_id']}")
            strict_downbeats = predicted_downbeats if strict_valid else []
            scores["downbeat"] = {str(ms): score.__dict__ for ms, score in
                                  event_metrics(target_downbeats, predicted_downbeats,
                                                frame_rate_hz=frame_rate).items()}
            strict_scores["downbeat"] = {str(ms): score.__dict__ for ms, score in
                                         event_metrics(target_downbeats, strict_downbeats,
                                                       frame_rate_hz=frame_rate).items()}
        outputs.append({"recording_id": row["recording_id"], "corpus": row["corpus"],
                        "start_frame": int(row["start_frame"]),
                        "feature_cache": str(row["feature_cache"]),
                        "split": row["split"], "task": task, "condition": condition,
                        "frame_rate_hz": frame_rate,
                        "question": question, "raw_response": generated["raw_text"],
                        "response": generated["text"], "raw_token_ids": generated["raw_token_ids"],
                        "eos": generated["eos"], "truncated": generated["truncated"],
                        "generation_tokens": generated["generated_tokens"],
                        "input_tokens": generated["input_tokens"], "strict_valid": strict_valid,
                        "malformed": malformed, "out_of_range_frames": out_of_range,
                        "target_beats": target_beats, "target_downbeats": target_downbeats,
                        "predicted_beats": predicted_beats, "predicted_downbeats": predicted_downbeats,
                        "strict_scores": strict_scores,
                        "exact_list_beats_recoverable": target_beats == predicted_beats,
                        "exact_list_beats_strict": bool(strict_valid and target_beats == predicted_beats),
                        "exact_count_beats": len(target_beats) == len(predicted_beats) if task != "downbeat_list" else None,
                        "exact_list_beats": target_beats == predicted_beats if task != "downbeat_list" else None,
                        "scores": scores})
    return outputs


def summarize_rows(rows: Sequence[dict]) -> dict[str, Any]:
    """Aggregate metrics by task/corpus while retaining record-level raw rows."""
    summary: dict[str, Any] = {"n": len(rows),
        "strict_validity": float(np.mean([r["strict_valid"] for r in rows])) if rows else None,
        "eos_rate": float(np.mean([r["eos"] for r in rows])) if rows else None,
        "truncation_rate": float(np.mean([r["truncated"] for r in rows])) if rows else None,
        "mean_input_tokens": float(np.mean([r["input_tokens"] for r in rows])) if rows else None,
        "mean_generation_tokens": float(np.mean([r["generation_tokens"] for r in rows])) if rows else None,
        "by_corpus": {}, "by_task": {}}
    groups = {"by_corpus": {k: [r for r in rows if r["corpus"] == k]
                             for k in sorted({r["corpus"] for r in rows})},
              "by_task": {k: [r for r in rows if r["task"] == k]
                          for k in sorted({r["task"] for r in rows})}}
    for group_name, group_rows in groups.items():
        for name, subset in group_rows.items():
            entry: dict[str, Any] = {"n": len(subset),
                                     "strict_validity": float(np.mean([r["strict_valid"] for r in subset]))}
            qa_rows = [r for r in subset if "answer_correct" in r]
            if qa_rows:
                labels = sorted({r["expected_answer"] for r in qa_rows})
                recalls = {label: float(np.mean([r["predicted_answer"] == label
                                                  for r in qa_rows if r["expected_answer"] == label]))
                           for label in labels}
                entry["answer_accuracy"] = float(np.mean([r["answer_correct"] for r in qa_rows]))
                entry["answer_macro_accuracy"] = float(np.mean(list(recalls.values())))
                entry["answer_label_counts"] = dict(Counter(r["expected_answer"] for r in qa_rows))
                entry["answer_per_class_recall"] = recalls
                matrix_labels = sorted(set().union(*(
                    set(r.get("class_labels", [])) | {r["expected_answer"], r["predicted_answer"]}
                    for r in qa_rows)))
                confusion = {label: {pred: 0 for pred in matrix_labels} for label in matrix_labels}
                for r in qa_rows:
                    confusion.setdefault(r["expected_answer"], {label: 0 for label in matrix_labels})
                    confusion[r["expected_answer"]][r["predicted_answer"]] = (
                        confusion[r["expected_answer"]].get(r["predicted_answer"], 0) + 1)
                entry["answer_confusion_matrix"] = {"labels": matrix_labels, "counts": confusion}
            for event in ("beat", "downbeat"):
                valid = [r for r in subset if event in r["scores"]]
                if not valid:
                    continue
                entry[event] = {str(ms): {metric: float(np.mean([r["scores"][event][str(ms)][metric]
                                                                  for r in valid]))
                                           for metric in ("precision", "recall", "f1")}
                                for ms in (20, 50, 70)}
                strict_valid = [r for r in valid if event in r.get("strict_scores", {})]
                entry[event]["strict"] = {
                    str(ms): {metric: float(np.mean([r["strict_scores"][event][str(ms)][metric]
                                                       for r in strict_valid]))
                              for metric in ("precision", "recall", "f1")}
                    for ms in (20, 50, 70)}
                entry[event]["exact_count"] = float(np.mean([
                    r[f"exact_count_{event}s"] if f"exact_count_{event}s" in r else
                    (len(r[f"target_{event}s"]) == len(r[f"predicted_{event}s"]))
                    for r in valid]))
                entry[event]["exact_list"] = float(np.mean([
                    r[f"exact_list_{event}s"] if f"exact_list_{event}s" in r else
                    (r[f"target_{event}s"] == r[f"predicted_{event}s"])
                    for r in valid]))
                entry[event]["exact_count_strict"] = float(np.mean([
                    (len(r[f"target_{event}s"]) == len(r[f"predicted_{event}s"])) and r["strict_valid"]
                    for r in valid]))
                entry[event]["exact_list_strict"] = float(np.mean([
                    (r[f"target_{event}s"] == r[f"predicted_{event}s"]) and r["strict_valid"]
                    for r in valid]))
                entry[event]["timing_mae_ms"] = float(np.mean([
                    np.mean(r["scores"][event]["50"]["timing_errors_frames"]) *
                    1000.0 / float(r.get("frame_rate_hz", 50.0))
                    for r in valid if r["scores"][event]["50"]["timing_errors_frames"]
                ])) if any(r["scores"][event]["50"]["timing_errors_frames"] for r in valid) else None
            summary[group_name][name] = entry
    return summary

