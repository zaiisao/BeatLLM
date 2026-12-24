"""Global feature extraction, local language generation, and event stitching."""
import math
import re

import torch

from beatllm.encoders import FPS, slice_features
from beatllm.tasks import TRACKING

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
def predict(model, spect, requests, length=5.,
            overlap=1., batch_size=4, max_new_tokens=512,
            full_adapter_context=False):
    """Predict several questions about one exact excerpt."""
    model.eval()
    features = model.encode(spect)
    adapter_outputs = model.adapter(features) if full_adapter_context else None
    duration = len(spect) / FPS
    windows_by_request = [[] for _ in requests]
    if duration > length:
        music_by_span = {}
        for request_index, request in enumerate(requests):
            spans = windows(duration, length, overlap) if request["task"] in TRACKING else [
                (0., duration, 0., duration)
            ]
            for offset in range(0, len(spans), batch_size):
                chunk = spans[offset:offset + batch_size]
                prompts = []
                for start, end, _, _ in chunk:
                    span = (start, end)
                    if span not in music_by_span:
                        if adapter_outputs is None:
                            streams = (
                                features if len(spans) == 1
                                else slice_features(features, start, end)
                            )
                            music_by_span[span] = model.music_embeddings(streams)
                        else:
                            music_by_span[span] = model.music_embeddings_from_adapter(
                                adapter_outputs, start, end
                            )
                    prompts.append(model.prompt_from_music(
                        music_by_span[span], request["question"]
                    ))
                predictions = model.generate(prompts, max_new_tokens=max_new_tokens)
                for span_index, (span, prediction) in enumerate(zip(chunk, predictions), start=offset):
                    start, end, owned_start, owned_end = span
                    window = dict(start=start, end=end, owned=[owned_start, owned_end], **prediction)
                    windows_by_request[request_index].append((span_index, window))
    else:
        music = model.music_embeddings(features)
        batch_rows = [
            (request_index, model.prompt_from_music(music, request["question"]))
            for request_index, request in enumerate(requests)
        ]
        batch_rows.sort(key=lambda item: item[1].shape[1])
        for offset in range(0, len(batch_rows), batch_size):
            chunk = batch_rows[offset:offset + batch_size]
            predictions = model.generate(
                [prompt for _, prompt in chunk], max_new_tokens=max_new_tokens
            )
            for (request_index, _), prediction in zip(chunk, predictions):
                window = dict(start=0., end=duration, owned=[0., duration], **prediction)
                windows_by_request[request_index].append((0, window))

    results = []
    for request_index, request in enumerate(requests):
        task = request["task"]
        windows_for_request = [window for _, window in sorted(windows_by_request[request_index])]
        events, valid = [], []
        if task in TRACKING:
            for window in windows_for_request:
                parsed, strict = parse_events(
                    window["text"], task, window["end"] - window["start"], window["eos"]
                )
                owned_start, owned_end = window["owned"]
                events.extend(
                    (window["start"] + time, kind)
                    for time, kind in parsed
                    if owned_start <= window["start"] + time < owned_end
                )
                valid.append(strict)
        results.append({
            "events": sorted(events),
            "windows": windows_for_request,
            "strict_valid": all(valid) if task in TRACKING else None,
            "text": "\n".join(window["text"] for window in windows_for_request),
        })
    return results
