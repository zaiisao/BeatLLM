"""Reuse the upstream BeatTrackingDataset and its annotation availability mask."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from .tasks import QUESTIONS, targets


def read_manifest(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def native_dataset(root, name, recordings):
    if name == "explore_this":
        from explore_this.dataset.dataset import BeatTrackingDataset
    elif name == "beat_this":
        from beat_this.dataset.dataset import BeatTrackingDataset
    else:
        raise ValueError(name)
    return BeatTrackingDataset(sorted(set(recordings)), Path(root),
                               train_length=None, deterministic=True, augmentations={})


def recording_id(native_item):
    return Path(native_item["spect_path"]).parent.as_posix()


def reference_times(item, start, frames):
    lo, hi = start / 50, (start + frames) / 50
    def crop(values):
        values = np.frombuffer(values, dtype=np.float64)
        return (values[(values >= lo) & (values < hi)] - lo).tolist()
    return crop(item["truth_orig_beat"]), (
        crop(item["truth_orig_downbeat"]) if bool(item["downbeat_mask"]) else None)


class MusicQA(Dataset):
    """A fixed manifest specifies recordings, temporal crops, and questions.

    The upstream dataset owns storage, annotations, spectrograms and metadata.
    The manifest owns the experiment split and example selection.
    """

    def __init__(self, data_root, encoder, manifest):
        self.rows = read_manifest(manifest)
        ids = {row["recording_id"] for row in self.rows}
        self.native = native_dataset(data_root, encoder, ids)
        self.index = {recording_id(item): i for i, item in enumerate(self.native.items)}
        if ids != self.index.keys():
            raise ValueError(f"Missing upstream recordings: {sorted(ids - self.index.keys())}")

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        item = self.native[self.index[row["recording_id"]]]
        start = int(row["start_frame"])
        frames = int(row["frames"])
        if start < 0 or frames <= 0 or start + frames > len(item["spect"]):
            raise ValueError(f"Invalid crop: {row}")
        b, db = reference_times(item, start, frames)
        task = row["task"]
        definitions = targets(b, db, frames)
        if task in QUESTIONS:
            if task not in definitions:
                raise ValueError(f"Target unavailable: {task} in {row['recording_id']}")
            answer = definitions[task]
            if "answer" in row and row["answer"] != answer:
                raise ValueError(f"Manifest answer disagrees with annotation: {row}")
        else:
            # Additional relational tasks may carry an independently validated
            # question and answer in a frozen manifest.
            answer = row["answer"]
        question = row["question"] if "question" in row else QUESTIONS[task]
        return {"recording_id": row["recording_id"], "start_frame": start,
                "frames": frames, "task": task, "question": question, "answer": answer,
                "spect": torch.as_tensor(item["spect"][start:start+frames], dtype=torch.float32),
                "beats": b, "downbeats": db}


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
