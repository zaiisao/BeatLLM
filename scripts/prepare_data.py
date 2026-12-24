"""Build fixed crop manifests from upstream recordings and splits."""
import argparse
import json
from pathlib import Path

from beatllm.data import reference_times, upstream_data_api
from beatllm.tasks import QUESTIONS, targets


def make_manifest(root, encoder, split, fold=None):
    _, data_module_class, prepare_annotations = upstream_data_api(encoder)
    data_module = data_module_class(
        data_dir=Path(root), train_length=None, augmentations={},
        test_dataset="gtzan", no_val=False, fold=fold,
    )
    data_module.setup("fit")
    native = data_module.train_dataset if split == "train" else data_module.val_dataset

    for index, item in enumerate(native.items):
        frames_total = native.get_frame_count(index)
        for start in range(0, frames_total, 250):
            frames = min(250, frames_total - start)
            beats, downbeats = reference_times(
                item, start, frames, prepare_annotations, native.fps
            )
            for task, answer in targets(beats, downbeats, frames).items():
                yield dict(recording_id=item["spect_path"].parent.as_posix(), start_frame=start, frames=frames,
                           task=task, question=QUESTIONS[task], answer=answer)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--encoder", choices=("beat_this", "explore_this"), default="explore_this")
    parser.add_argument("--split", choices=("train", "val"), required=True)
    parser.add_argument("--fold", type=int, choices=range(8), default=None)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as output:
        for row in make_manifest(args.data_root, args.encoder, args.split, args.fold):
            output.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    main()
