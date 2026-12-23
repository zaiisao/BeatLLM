"""Global feature extraction, local language generation, and event stitching."""
import math
import re

import torch

from .encoders import FPS, slice_features
from .tasks import TRACKING

NUMBER = r"[-+]?\d+(?:\.\d{1,3})?"
TYPED = re.compile(rf"^({NUMBER})\s*(?:(?::|,)\s*|\s*)\(?\s*(DB|B)\s*\)?$", re.I)
STRICT_EVENT = re.compile(r"\d+\.\d{2}\s*:\s*(DB|B)")


def parse_events(text, task, duration, eos):
    """Return recoverable native-grid events and separate strict validity.

    Preserve explicitly typed events and mark malformed sequences invalid.
    The historical numeric fallback is reproduced for joint beat scores only.
    """
    text = text.strip()
    if text.upper() == "NONE":
        return [], bool(eos)

    if task == "joint_list":
        lines = [line.strip() for line in text.splitlines() if line.strip()]
        pairs = [TYPED.fullmatch(line) for line in lines]
        if lines and all(pairs):
            values = [(float(m[1]), m[2].upper()) for m in pairs]
        else:
            pairs = [re.fullmatch(r"([-+]?\d+\.\d{2})\s*:\s*(DB|B)", line) for line in lines]
            values = [(float(m[1]), m[2]) for m in pairs if m]
            if not values:
                values = [(float(x), "B") for x in re.findall(
                    r"(?<![A-Za-z])[-+]?(?:\d+(?:\.\d*)?|\.\d+)", text)]
        grammar = bool(lines) and all(STRICT_EVENT.fullmatch(line) for line in lines)
    else:
        values = [(float(m[0]), "DB" if task == "downbeat_list" else "B")
                  for m in re.finditer(rf"(?<![\w.]){NUMBER}(?![\w.])", text)]
        grammar = re.fullmatch(r"\d+\.\d{2}(?:\s*,\s*\d+\.\d{2})*", text) is not None

    quantized = [(math.floor(t * FPS + 0.5) / FPS, k) for t, k in values if 0 <= t < duration]
    ts = [t for t, _ in quantized]
    strict = bool(eos and grammar and len(values) == len(quantized)
                  and ts == sorted(set(ts)) and all(0 <= t < duration for t in ts)
                  and all(abs(q-t) < 1e-8 for (q, _), (t, _) in zip(quantized, values)))
    return sorted(dict(quantized).items()), strict


def windows(duration, length=5., overlap=1.):
    if not 0 <= overlap < length or duration <= 0:
        raise ValueError("Expected positive duration and 0 <= overlap < length")
    starts = [0.]
    while starts[-1] + length < duration - 1e-9:
        starts.append(starts[-1] + length - overlap)
    ends = [min(duration, s + length) for s in starts]
    bounds = [0.] + [(a+b)/2 for a, b in zip(ends[:-1], starts[1:])] + [duration]
    return list(zip(starts, ends, bounds[:-1], bounds[1:]))


@torch.no_grad()
def predict(model, spect, question, task="joint_list", local=True, length=5.,
            overlap=1., batch_size=4, max_new_tokens=512):
    model.eval()
    features = model.encode(spect)
    duration = len(spect) / FPS
    spans = windows(duration, length, overlap) if local and task in TRACKING else [(0., duration, 0., duration)]
    outputs, events, valid = [], [], []
    for i in range(0, len(spans), batch_size):
        chunk = spans[i:i+batch_size]
        # With a single window, keep the complete original feature stream.
        prompts = [model.prompt(features if len(spans) == 1 else slice_features(features, s, e), question)
                   for s, e, _, _ in chunk]
        predictions = model.generate(prompts, max_new_tokens=max_new_tokens)
        for (s, e, lo, hi), pred in zip(chunk, predictions):
            outputs.append(dict(start=s, end=e, owned=[lo, hi], **pred))
            if task in TRACKING:
                parsed, strict = parse_events(pred["text"], task, e-s, pred["eos"])
                events.extend((s+t, k) for t, k in parsed if lo <= s+t < hi)
                valid.append(strict)
    return {"events": sorted(events), "windows": outputs,
            "strict_valid": all(valid) if task in TRACKING else None,
            "text": "\n".join(p["text"] for p in outputs)}
