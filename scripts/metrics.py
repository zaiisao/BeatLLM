"""Continuous-time one-to-one evaluation. Never score against rounded labels."""
from collections import Counter
import math
import re

import numpy as np
from mir_eval.util import match_events


def event_scores(reference, prediction, tolerance):
    ref, pred = np.sort(reference), np.sort(prediction)
    pairs = match_events(ref, pred, tolerance + 1e-9)
    n = len(pairs)
    return dict(
        f1=2*n/(len(ref)+len(pred)) if len(ref)+len(pred) else 1.,
        precision=n/len(pred) if len(pred) else float(not len(ref)),
        recall=n/len(ref) if len(ref) else float(not len(pred)),
        mae_ms=float(np.mean([abs(ref[i]-pred[j]) for i, j in pairs])*1000) if n else None,
    )


def tracking_scores(events, beats, downbeats, task):
    result = {}
    for kind, reference in (("beat", beats), ("downbeat", downbeats)):
        if reference is None or task == "beat_list" and kind == "downbeat" or task == "downbeat_list" and kind == "beat":
            continue
        predicted = [t for t, label in events if kind == "beat" or label == "DB"]
        result[kind] = {str(ms): event_scores(reference, predicted, ms/1000) for ms in (20, 50, 70)}
    return result


def qa_scores(task, answer, prediction):
    prediction = prediction.strip()
    scores = {"exact": prediction == answer.strip()}
    if task == "overall_tempo":
        match = re.fullmatch(r"(\d+(?:\.\d+)?)\s*(?:BPM)?", prediction, re.I)
        bpm = float(match[1]) if match else None
        error = abs(bpm - float(answer)) if bpm is not None and math.isfinite(bpm) else None
        scores.update(valid=error is not None, within_0_51_bpm=error is not None and error <= .51,
                      mae_bpm=error)
    if task == "beats_per_complete_bar":
        def counts(s):
            return [int(n) for n in s.split(",")] if re.fullmatch(r"\d+(?:\s*,\s*\d+)*", s) else []
        p, a = counts(prediction), counts(answer)
        scores.update(valid=bool(p), exact=p == a,
                      first=bool(p) and p[0] == a[0],
                      modal=bool(p) and Counter(p).most_common(1)[0][0] == Counter(a).most_common(1)[0][0])
    return scores
