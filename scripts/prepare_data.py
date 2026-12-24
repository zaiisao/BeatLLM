"""Prepare fixed crop manifests from upstream dataset splits."""
import argparse
import json
from pathlib import Path

from beatllm.data import recording_id, reference_times, upstream_data_api
from beatllm.tasks import QUESTIONS, targets


def make_manifest(root, encoder, recordings, length, tasks):
    """Use only explicitly selected recordings; keep the final partial crop."""
    dataset_class, _, prepare_annotations = upstream_data_api(encoder)
    native = dataset_class(
        sorted(set(recordings)),
        Path(root),
        train_length=None,
        deterministic=True,
        augmentations={},
    )
    if set(recordings) != {recording_id(item) for item in native.items}:
        raise ValueError("Upstream skipped one or more selected recordings")
    for i, source in enumerate(native.items):
        rid = recording_id(source)
        total = native.get_frame_count(i)
        for start in range(0, total, length):
            frames = min(length, total - start)
            beats, downbeats = reference_times(
                source, start, frames, prepare_annotations, native.fps
            )
            for task, answer in targets(beats, downbeats, frames).items():
                if task in tasks:
                    yield dict(recording_id=rid, start_frame=start, frames=frames,
                               task=task, question=QUESTIONS[task], answer=answer)


def split_recordings(root, encoder, split, fold=None):
    _, data_module_class, _ = upstream_data_api(encoder)
    data_module = data_module_class(
        data_dir=Path(root),
        train_length=None,
        augmentations={},
        test_dataset="gtzan",
        no_val=False,
        fold=fold,
    )
    data_module.setup("fit")

    training = set(data_module.train_items)
    validation = set(data_module.val_items)
    if training & validation:
        raise ValueError("Upstream training and validation splits overlap")
    return sorted(training if split == "train" else validation)


def main():
    p = argparse.ArgumentParser(description="Expand a verified split's recording IDs into fixed crop QA examples")
    p.add_argument("--data-root", required=True)
    p.add_argument("--encoder", choices=("beat_this", "explore_this"), default="explore_this")
    selection = p.add_mutually_exclusive_group(required=True)
    selection.add_argument("--items", type=Path, help="explicit corpus/recording IDs, one per line")
    selection.add_argument("--split", choices=("train", "val"),
                           help="use the upstream single split or the selected fold")
    p.add_argument("--fold", type=int, help="official eight-fold validation index")
    p.add_argument("--frames", type=int, default=250)
    p.add_argument("--tasks", nargs="+", choices=tuple(QUESTIONS), default=list(QUESTIONS))
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    if args.frames <= 0:
        p.error("--frames must be positive")
    if args.items is not None:
        if args.fold is not None:
            p.error("--fold can only be used with --split")
        ids = [x.strip() for x in args.items.read_text().splitlines() if x.strip()]
    else:
        ids = split_recordings(args.data_root, args.encoder, args.split, args.fold)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as f:
        for row in make_manifest(args.data_root, args.encoder, ids, args.frames, args.tasks):
            f.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    main()
