#!/usr/bin/env python3
"""Compute individual vs joint tracking consistency and meter confusion matrices for O2-250."""
from __future__ import annotations

from collections import Counter, defaultdict
import json
from pathlib import Path

import numpy as np

from beatllm.evaluation.metrics import event_metrics
from beatllm.evaluation.parsing import parse_joint_events, parse_timestamp_list

EVAL_DIR = Path("experiments/qc_retrieval/eval")
OUT_DIR = Path("experiments/representation_comprehension_audit")


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text().splitlines() if l.strip()]


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    consistency = {}
    meter_cm = defaultdict(lambda: defaultdict(int))

    for dur in (5, 10, 20, 30):
        rows = read_jsonl(EVAL_DIR / f"o2_250_dev{dur}s.jsonl")
        by_rec = defaultdict(dict)
        for r in rows:
            by_rec[r["recording_id"]][r["task"]] = r

        beat_agreements, db_agreements, db_subset_rates = [], [], []
        beat_disagreements, db_disagreements = 0, 0

        for rec_id, tasks in by_rec.items():
            if "joint_list" not in tasks:
                continue
            jr = tasks["joint_list"]
            pj = parse_joint_events(jr["response"], duration_s=float(dur), frame_rate_hz=50.0, eos=jr["eos"])
            jb, jd = list(pj.recoverable_beats), list(pj.recoverable_downbeats)

            # Downbeat-as-subset-of-beats consistency in joint prediction
            if jd:
                jb_set = set(jb)
                sub_ok = sum(1 for d in jd if any(abs(d - b) <= 2 for b in jb_set))
                db_subset_rates.append(sub_ok / len(jd))

            if "beat_list" in tasks:
                br = tasks["beat_list"]
                pb = parse_timestamp_list(br["response"], duration_s=float(dur), frame_rate_hz=50.0, eos=br["eos"])
                ib = list(pb.recoverable_frames)
                m = event_metrics(ib, jb, frame_rate_hz=50.0)[50]
                beat_agreements.append(m.f1)
                beat_disagreements += abs(len(ib) - len(jb))

            if "downbeat_list" in tasks:
                dr = tasks["downbeat_list"]
                pd = parse_timestamp_list(dr["response"], duration_s=float(dur), frame_rate_hz=50.0, eos=dr["eos"])
                idb = list(pd.recoverable_frames)
                m = event_metrics(idb, jd, frame_rate_hz=50.0)[50]
                db_agreements.append(m.f1)
                db_disagreements += abs(len(idb) - len(jd))

        # Meter confusion matrix
        for r in rows:
            if r["task"] == "beats_per_complete_bar":
                exp = r.get("expected_num")
                pred = r.get("pred_num")
                exp_k = str(int(round(exp))) if exp is not None else "UNK"
                pred_k = str(int(round(pred))) if pred is not None else "INVALID"
                meter_cm[exp_k][pred_k] += 1

        consistency[f"{dur}s"] = {
            "n_recordings": len(by_rec),
            "beat_agreement_f50": float(np.mean(beat_agreements)) if beat_agreements else None,
            "downbeat_agreement_f50": float(np.mean(db_agreements)) if db_agreements else None,
            "beat_total_abs_count_diff": int(beat_disagreements),
            "downbeat_total_abs_count_diff": int(db_disagreements),
            "joint_downbeat_subset_of_beats_rate": float(np.mean(db_subset_rates)) if db_subset_rates else None,
        }

    out = {
        "individual_vs_joint_consistency": consistency,
        "meter_confusion_matrix": {k: dict(v) for k, v in sorted(meter_cm.items())},
    }
    (OUT_DIR / "individual_joint_consistency.json").write_text(json.dumps(out, indent=2))
    print(f"Saved {OUT_DIR / 'individual_joint_consistency.json'}")
    for dur, v in consistency.items():
        print(f"  {dur}: beat_agree={v['beat_agreement_f50']:.3f} db_agree={v['downbeat_agreement_f50']:.3f} db_subset={v['joint_downbeat_subset_of_beats_rate']:.3f}")


if __name__ == "__main__":
    main()
