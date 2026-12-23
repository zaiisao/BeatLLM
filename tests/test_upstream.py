"""Integration tests with the pinned upstream classes and synthetic inputs."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import torch

from beatllm.data import MusicQA, make_manifest
from beatllm.encoders import load_encoder
from beatllm.tasks import QUESTIONS


class UpstreamTests(unittest.TestCase):
    def test_upstream_checkpoint_and_feature_shapes(self):
        from beat_this.model.beat_tracker import BeatThis
        from explore_this.model.beat_tracker import ExploreThis

        torch.manual_seed(3)
        spec = torch.randn(250, 128)
        cases = [
            ("beat_this", BeatThis, dict(transformer_dim=64, n_layers=1), [0]),
            ("explore_this", ExploreThis, dict(transformer_dim=256, n_layers=3,
                                                max_subgrid_downbeat_meter=7), [0, 1, 2, "pre_grid"]),
        ]
        with TemporaryDirectory() as directory:
            for name, cls, hparams, transformer_layers in cases:
                upstream = cls(**hparams).eval()
                checkpoint = Path(directory) / (name + ".ckpt")
                torch.save({"hyper_parameters": hparams,
                            "state_dict": {"model."+k: v for k,v in upstream.state_dict().items()}}, checkpoint)
                encoder = load_encoder(
                    name,
                    str(checkpoint),
                    device="cpu",
                    transformer_layers=transformer_layers,
                    include_logits=name == "beat_this",
                )
                streams = encoder(spec)
                self.assertEqual(set(streams), set(encoder.dimensions))
                for key, stream in streams.items():
                    self.assertEqual(stream.values.shape, (len(stream.times), encoder.dimensions[key]))
                    self.assertTrue(torch.isfinite(stream.values).all())
                self.assertEqual(len(streams["transformer"].times), 250)
                if name == "beat_this":
                    with torch.no_grad():
                        native = upstream(spec[None])
                    torch.testing.assert_close(streams["logits"].values,
                        torch.stack((native["beat"][0], native["downbeat"][0]), -1))
                self.assertTrue(all(not p.requires_grad for p in encoder.parameters()))

    def test_dataset_and_partial_annotations(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            for name, has_db in [("complete", True), ("beatonly", False)]:
                spect = root / "audio/spectrograms" / name / "song"
                spect.mkdir(parents=True)
                np.save(spect / "track.npy", np.zeros((250, 128), dtype=np.float32))
                anno = root / "annotations" / name
                (anno / "annotations/beats").mkdir(parents=True)
                (anno / "info.json").write_text(json.dumps({"has_downbeats": has_db}))
                b = np.arange(9) * .5 + .103
                np.savetxt(anno / "annotations/beats/song.beats",
                           np.column_stack((b, np.arange(9)%4+1)) if has_db else b)
            for name in ("beat_this", "explore_this"):
                rows = list(make_manifest(root, name, ["complete/song", "beatonly/song"], 250, QUESTIONS))
                self.assertEqual(len(rows), 7)
                manifest = root / "examples.jsonl"
                manifest.write_text("\n".join(json.dumps(r) for r in rows))
                dataset = MusicQA(root, name, manifest)
                for row in dataset:
                    self.assertEqual(row["spect"].shape, (250, 128))
                    self.assertAlmostEqual(row["beats"][0], .103)
                    self.assertEqual(row["downbeats"] is None, row["recording_id"].startswith("beatonly"))


if __name__ == "__main__":
    unittest.main()
