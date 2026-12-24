"""Reuse the upstream BeatTrackingDataset and its annotation availability mask."""
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from .tasks import QUESTIONS, targets


def read_manifest(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def upstream_data_api(name):
    if name == "explore_this":
        from explore_this.dataset.dataset import (
            BeatDataModule,
            BeatTrackingDataset,
            prepare_annotations,
        )
    elif name == "beat_this":
        from beat_this.dataset.dataset import (
            BeatDataModule,
            BeatTrackingDataset,
            prepare_annotations,
        )
    else:
        raise ValueError(name)

    return BeatTrackingDataset, BeatDataModule, prepare_annotations


def recording_id(native_item):
    return Path(native_item["spect_path"]).parent.as_posix()


def reference_times(item, start, frames, prepare_annotations, fps):
    annotations = prepare_annotations(item, start, start + frames, fps)
    beats = np.frombuffer(annotations[2], dtype=np.float64).tolist()
    downbeats = None
    if bool(item["downbeat_mask"]):
        downbeats = np.frombuffer(annotations[3], dtype=np.float64).tolist()
    return beats, downbeats


class MusicQA(Dataset):
    """A fixed manifest specifies recordings, temporal crops, and questions.

    The upstream dataset owns storage, annotations, spectrograms and metadata.
    The manifest owns the experiment split and example selection.
    """

    def __init__(self, data_root, encoder, manifest):
        self.rows = read_manifest(manifest)
        ids = {row["recording_id"] for row in self.rows}
        dataset_class, _, self.prepare_annotations = upstream_data_api(encoder)
        self.native = dataset_class(
            sorted(ids),
            Path(data_root),
            train_length=None,
            deterministic=True,
            augmentations={},
        )
        self.index = {recording_id(item): i for i, item in enumerate(self.native.items)}
        if ids != self.index.keys():
            raise ValueError(f"Missing upstream recordings: {sorted(ids - self.index.keys())}")

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        native_index = self.index[row["recording_id"]]
        item = self.native.items[native_index]
        start = int(row["start_frame"])
        frames = int(row["frames"])
        if start < 0 or frames <= 0 or start + frames > self.native.get_frame_count(native_index):
            raise ValueError(f"Invalid crop: {row}")
        beats, downbeats = reference_times(
            item, start, frames, self.prepare_annotations, self.native.fps
        )
        task = row["task"]
        definitions = targets(beats, downbeats, frames)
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
        spect = np.require(
            self.native._get_spect(item)[start:start + frames], requirements="W"
        )
        return {"recording_id": row["recording_id"], "start_frame": start,
                "frames": frames, "task": task, "question": question, "answer": answer,
                "spect": torch.as_tensor(spect, dtype=torch.float32),
                "beats": beats, "downbeats": downbeats}
