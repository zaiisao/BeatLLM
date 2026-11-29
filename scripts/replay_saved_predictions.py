#!/usr/bin/env python3
"""Replay saved timestamp predictions with the canonical integer-frame scorer.

This is CPU-only and never loads audio, labels from another split, or a model.
Supported historical envelopes contain `actual`, `raw`, `predictions`, or a
JSON list; each row must carry target frames and either raw text or predicted
frames. Outputs are written to a caller-selected path outside the source tree.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from beatllm.evaluation.metrics import event_metrics
from beatllm.evaluation.parsing import parse_timestamp_list


ALLOWED_CORPORA = {"asap", "ballroom", "candombe", "guitarset", "beatles",
                   "groove_midi", "harmonix", "smc", "rwc", "hjdb",
                   "candombe", "jaah", "tapcorrect", "hainsworth",
                   "filosax", "simac"}


def rows_from_payload(payload: Any) -> tuple[list[dict], dict | None]:
    if isinstance(payload, list):
        return payload, None
    if not isinstance(payload, dict):
        raise ValueError("historical prediction file must contain an object or list")
    for key in ("actual", "raw", "predictions", "examples"):
        if isinstance(payload.get(key), list):
            summary = payload.get("actual_summary", payload.get("summary"))
            return payload[key], summary if isinstance(summary, dict) else None
    raise ValueError("no supported prediction-row list found in saved artifact")


def _frame_predictions(record: dict, duration_s: float, rate: float):
    if "predicted_frames" in record:
        values = [int(x) for x in record["predicted_frames"]]
        valid = [x for x in values if 0 <= x < round(duration_s * rate)]
        return tuple(sorted(set(valid))), None, True
    raw = record.get("raw", record.get("raw_response", record.get("response")))
    if raw is None:
        raise ValueError("prediction row needs raw response text or predicted_frames")
    parsed = parse_timestamp_list(str(raw), duration_s=duration_s,
                                  frame_rate_hz=rate,
                                  eos=bool(record.get("eos", False)))
    return parsed.recoverable_frames, parsed, parsed.strict_valid


def replay_file(source: Path, duration_s: float, rate: float) -> dict:
    payload = json.loads(source.read_text())
    rows, historical_summary = rows_from_payload(payload)
    records, corpus_groups = [], {}
    for index, row in enumerate(rows):
        corpus = str(row.get("corpus", row.get("dataset", "unknown"))).lower()
        if corpus in {"gtzan", "confirmation", "test", "independent_test"}:
            raise RuntimeError(f"refusing sealed/test-like row {row.get('recording_id')}")
        if corpus not in ALLOWED_CORPORA:
            raise ValueError(f"unrecognized corpus {corpus!r}; refusing to score unknown split provenance")
        if row.get("split") not in (None, "development", "dev", "validation"):
            raise RuntimeError(f"saved row is not development data: {row.get('split')}")
        target = row.get("target_frames", row.get("reference_frames"))
        if target is None:
            raise ValueError(f"row {row.get('recording_id')} lacks target_frames")
        predicted, parsed, is_strict = _frame_predictions(row, duration_s, rate)
        scores = {str(ms): score.__dict__ for ms, score in
                  event_metrics(target, predicted, frame_rate_hz=rate).items()}
        strict_pred = predicted if is_strict else []
        strict_scores = (None if parsed is None and "predicted_frames" in row else
                         {str(ms): score.__dict__ for ms, score in
                          event_metrics(target, strict_pred, frame_rate_hz=rate).items()})
        result = {
            "recording_id": row.get("recording_id", f"row-{index}"), "corpus": corpus,
            "target_frames": [int(x) for x in target], "predicted_frames": list(predicted),
            "raw_response": row.get("raw", row.get("raw_response", row.get("response"))),
            "eos": row.get("eos"), "strict_valid": is_strict,
            "truncated": row.get("truncated", row.get("hit_token_limit")),
            "exact_count": len(target) == len(predicted),
            "exact_list": list(map(int, target)) == list(predicted),
            "scores_recoverable": scores, "scores_strict": strict_scores,
            "parsed_out_of_range_frames": list(parsed.out_of_range_frames) if parsed else [],
            "parsed_duplicate_frames": list(parsed.duplicate_frames) if parsed else [],
        }
        records.append(result)
        corpus_groups.setdefault(corpus, []).append(result)

    def summarize(subset):
        out = {"n": len(subset), "exact_count": float(np.mean([r["exact_count"] for r in subset])),
               "exact_list": float(np.mean([r["exact_list"] for r in subset])),
               "strict_validity": float(np.mean([r["strict_valid"] for r in subset]))}
        out["recoverable"] = {str(ms): {
            "precision": float(np.mean([r["scores_recoverable"][str(ms)]["precision"] for r in subset])),
            "recall": float(np.mean([r["scores_recoverable"][str(ms)]["recall"] for r in subset])),
            "f1": float(np.mean([r["scores_recoverable"][str(ms)]["f1"] for r in subset]))}
            for ms in (20, 50, 70)}
        strict_subset = [r for r in subset if r["scores_strict"] is not None]
        out["strict_n"] = len(strict_subset)
        out["strict"] = ({str(ms): {
            "precision": float(np.mean([r["scores_strict"][str(ms)]["precision"] for r in strict_subset])),
            "recall": float(np.mean([r["scores_strict"][str(ms)]["recall"] for r in strict_subset])),
            "f1": float(np.mean([r["scores_strict"][str(ms)]["f1"] for r in strict_subset]))}
            for ms in (20, 50, 70)} if strict_subset else None)
        return out

    result = {"source_file": str(source), "duration_s": duration_s,
              "frame_rate_hz": rate, "n": len(records), "summary": summarize(records),
              "by_corpus": {name: summarize(group) for name, group in sorted(corpus_groups.items())},
              "historical_summary": historical_summary}
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, type=Path,
                        help="saved development prediction JSON")
    parser.add_argument("--output", required=True, type=Path,
                        help="new JSON result path; use external storage")
    parser.add_argument("--duration-seconds", type=float, default=5.0)
    parser.add_argument("--frame-rate", type=float, default=50.0)
    args = parser.parse_args()
    result = replay_file(args.input, args.duration_seconds, args.frame_rate)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite {args.output}")
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"output": str(args.output), "summary": result["summary"],
                      "by_corpus": result["by_corpus"]}, indent=2))


if __name__ == "__main__":
    main()
