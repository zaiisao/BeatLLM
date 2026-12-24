import types
import unittest
from unittest.mock import patch

import torch
from torch import nn

from beatllm.encoders import BeatThisEncoder, ExploreThisEncoder


class ResidualBlock(nn.Module):
    def __init__(self, value, width):
        super().__init__()
        self.value = value
        self.linear1 = nn.Linear(width, width)

    def forward(self, x):
        return x * 0 + self.value


class ScaleOutput(nn.Module):
    def forward(self, x):
        return 2 * x


class BeatTransformer(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList([
            nn.ModuleList([ResidualBlock(0, 2), ResidualBlock(i + 1, 2)])
            for i in range(6)
        ])
        self.norm = ScaleOutput()

    def forward(self, x):
        for attention, feed_forward in self.layers:
            x = attention(x) + x
            x = feed_forward(x) + x
        return self.norm(x)


class BeatModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.transformer_blocks = BeatTransformer()
        self.frontend = nn.Linear(1, 2)
        self.task_heads = nn.Module()
        self.task_heads.beat_downbeat_lin = nn.Linear(2, 2)
        self.task_heads.forward = lambda x: {"beat": x[..., :1], "downbeat": x[..., 1:]}


class TransformerStack(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList()

    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        return (x,)


class FakeGrid:
    def __init__(self):
        self.features = torch.zeros(1, 2, 101, 3)
        self.mask = torch.ones(1, 2, dtype=torch.bool)


class FakeGridProcessor:
    window_size = 1
    bin_size = 2

    def __init__(self):
        self.bin_minimums = torch.ones(101)

    def probabilities(self, features):
        return features[..., 0].softmax(dim=-1)

    def bin_frequencies(self, features):
        adjustment = 1 + features[..., 1].sigmoid() * (self.bin_size - 1)
        return self.bin_minimums.to(features) * adjustment

    def phases(self, features):
        return features[..., 2]


class FakeSubgridProcessor:
    input_size = 280

    def split_combined_state(self, index):
        return index % 10, index // 10


class ExploreModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.transformer_blocks = TransformerStack()
        self.transformer_blocks.layers = nn.ModuleList([
            nn.Sequential(nn.Identity(), ResidualBlock(i + 1, 2)) for i in range(3)
        ])
        self.grid_block = nn.Module()
        self.grid_block.layers = nn.ModuleList([nn.Identity(), nn.Identity(), nn.Linear(1, 2)])
        self.subgrid_block = nn.Module()
        self.subgrid_block.transformer = nn.Linear(1, 2)
        self.subgrid_block.final_projection = nn.Linear(1, 280)
        self.subgrid_block.subgrid_processor = FakeSubgridProcessor()
        self.grid_block.grid_processor = FakeGridProcessor()

    def pre_grid_forward(self, spect):
        x = torch.zeros(spect.shape[0], 2, 2)
        for layer in self.transformer_blocks.layers:
            x = layer(x)
        return x

    def grid_forward(self, x):
        self.grid_block.layers[2](torch.zeros(1, 2, 1))
        return FakeGrid()

    def subgrid_forward(self, x, grid):
        self.subgrid_block.transformer(torch.zeros(1, 2, 1))
        features = self.subgrid_block.final_projection(torch.zeros(1, 2, 1))
        return types.SimpleNamespace(features=features)


class EncoderLayerTests(unittest.TestCase):
    def test_configured_dimensions_and_selected_layers(self):
        beat_package = types.ModuleType("beat_this")
        beat_package.__path__ = []
        beat_inference = types.ModuleType("beat_this.inference")
        beat_inference.load_model = lambda checkpoint, device: BeatModel()
        beat_inference.zeropad = lambda spect, left=0, right=0: torch.nn.functional.pad(
            spect, (0, 0, left, right)
        )
        beat_package.inference = beat_inference
        with patch.dict("sys.modules", {"beat_this": beat_package,
                                         "beat_this.inference": beat_inference}):
            beat = BeatThisEncoder("unused", "cpu", (1, 5))
        self.assertEqual(beat.transformer_layers, (1, 5))
        self.assertEqual(beat.dimensions["transformer"], 4)

        explore_package = types.ModuleType("explore_this")
        explore_package.__path__ = []
        explore_inference = types.ModuleType("explore_this.inference")
        explore_inference.load_model = lambda checkpoint, device: ExploreModel()
        explore_package.inference = explore_inference
        with patch.dict("sys.modules", {"explore_this": explore_package,
                                         "explore_this.inference": explore_inference}):
            explore = ExploreThisEncoder("unused", "cpu", (0, 1, 2, "pre_grid"))
        self.assertEqual(explore.transformer_layers, (0, 1, 2, "pre_grid"))
        self.assertEqual(explore.dimensions["transformer"], 8)

    def test_beat_this_single_and_multiple_layer_extraction(self):
        encoder = BeatThisEncoder.__new__(BeatThisEncoder)
        nn.Module.__init__(encoder)
        encoder.model = BeatModel()
        encoder.transformer_layers = (5,)
        encoder.transformer_dimension = 2
        encoder.dimensions = {"transformer": 2}
        single = encoder(torch.zeros(2, 1))["transformer"].values
        self.assertEqual(single.shape, (2, 2))

        encoder.transformer_layers = (1, 5)
        encoder.dimensions = {"transformer": 4}
        multiple = encoder(torch.zeros(2, 1))["transformer"].values
        self.assertEqual(encoder.dimensions["transformer"], multiple.shape[-1])
        encoder.transformer_layers = (5,)
        encoder.dimensions = {"transformer": 2}
        final = encoder(torch.zeros(2, 1))["transformer"].values
        torch.testing.assert_close(multiple[:, 2:], final)

    def test_explore_this_historical_order_and_configurable_selection(self):
        model = ExploreModel()
        encoder = ExploreThisEncoder.__new__(ExploreThisEncoder)
        nn.Module.__init__(encoder)
        encoder.model = model
        encoder.transformer_dimension = 2
        encoder.transformer_layers = (0, 1, 2, "pre_grid")
        encoder.dimensions = {"transformer": 8, "grid": 101, "subgrid": 536}
        with patch("beatllm.explore_features._v2_beat_features",
                   side_effect=lambda gp, ft, pj, gt, st, mask, subgrid_processor:
                   (torch.ones(gp.shape[:2]), torch.zeros(gp.shape[:2]),
                    torch.ones(gp.shape[:2]))):
            historical = encoder(torch.zeros(2, 1))["transformer"].values
            encoder.transformer_layers = (2,)
            encoder.dimensions["transformer"] = 2
            single = encoder(torch.zeros(2, 1))["transformer"].values

        torch.testing.assert_close(historical, torch.tensor([1., 3., 5., 3.]).repeat(2, 2))
        torch.testing.assert_close(single, torch.full((2, 2), 5.0))
        self.assertEqual(encoder.dimensions["transformer"], single.shape[-1])


if __name__ == "__main__":
    unittest.main()
