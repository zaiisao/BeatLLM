"""Prepare fixed crop manifests from upstream dataset splits."""
import argparse
import json
from pathlib import Path

from beatllm.data import native_dataset, recording_id, reference_times
from beatllm.tasks import QUESTIONS, targets


def make_manifest(root, encoder, recordings, length, tasks):
    """Use only explicitly selected recordings; keep the final partial crop."""
    native = native_dataset(root, encoder, recordings)
    if set(recordings) != {recording_id(item) for item in native.items}:
        raise ValueError("Upstream skipped one or more selected recordings")
    for i, source in enumerate(native.items):
        rid = recording_id(source)
        item = native[i]
        total = len(item["spect"])
        for start in range(0, total, length):
            frames = min(length, total - start)
            b, db = reference_times(item, start, frames)
            for task, answer in targets(b, db, frames).items():
                if task in tasks:
                    yield dict(recording_id=rid, start_frame=start, frames=frames,
                               task=task, question=QUESTIONS[task], answer=answer)


def main():
    p = argparse.ArgumentParser(description="Expand a verified split's recording IDs into fixed crop QA examples")
    p.add_argument("--data-root", required=True)
    p.add_argument("--encoder", choices=("beat_this", "explore_this"), default="explore_this")
    p.add_argument("--items", type=Path, required=True, help="one upstream corpus/recording ID per line")
    p.add_argument("--frames", type=int, default=250)
    p.add_argument("--tasks", nargs="+", choices=tuple(QUESTIONS), default=list(QUESTIONS))
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    if args.frames <= 0:
        p.error("--frames must be positive")
    ids = [x.strip() for x in args.items.read_text().splitlines() if x.strip()]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as f:
        for row in make_manifest(args.data_root, args.encoder, ids, args.frames, args.tasks):
            f.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    main()
