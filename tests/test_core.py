import unittest
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn
from mir_eval.util import match_events

from beatllm.adapter import RhythmAdapter
from beatllm.encoders import Stream, slice_features
from scripts.inference import parse_events, windows
from scripts.metrics import event_scores, qa_scores, tracking_scores
from beatllm.model import BeatLLM
from beatllm.tasks import targets


class Tokenizer:
    eos_token_id = 1
    pad_token_id = 0

    def __call__(self, text, **kwargs):
        encode = lambda value: [ord(c) % 60 + 2 for c in value]
        if isinstance(text, list):
            return {"input_ids": [encode(value) for value in text]}
        return {"input_ids": encode(text)}

    def decode(self, ids, **kwargs):
        return str(ids)

    def apply_chat_template(self, messages, **kwargs):
        return self(messages[0]["content"])["input_ids"]


class TinyLM(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(64, 16)
        self.head = nn.Linear(16, 64)

    def get_input_embeddings(self):
        return self.emb

    def get_output_embeddings(self):
        return self.head

    def forward(self, inputs_embeds, logits_to_keep=None, **kwargs):
        hidden = inputs_embeds.cumsum(1)
        if logits_to_keep is not None:
            hidden = hidden[:, logits_to_keep]
        return SimpleNamespace(logits=self.head(hidden))


class TinyEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(4, 8)

    @torch.no_grad()
    def forward(self, spect):
        return {"transformer": Stream(self.linear(spect), torch.arange(len(spect)) / 50)}


class CoreTests(unittest.TestCase):
    def test_adapter_only_training(self):
        torch.manual_seed(0)
        encoder = TinyEncoder()
        adapter = RhythmAdapter({"transformer": 8}, 16, width=16, heads=4, layers=1)
        llm = TinyLM()
        model = BeatLLM(encoder, adapter, llm, Tokenizer(), target_only_logits=True).eval()
        streams = model.encode(torch.randn(8, 4))
        loss = model(streams, "beats?", "0.02")
        model.target_only_logits = False
        torch.testing.assert_close(loss, model(streams, "beats?", "0.02"))
        model.train()
        self.assertFalse(model.encoder.training)
        self.assertFalse(model.llm.training)
        before = adapter.output[-1].weight.detach().clone()
        loss = model(streams, "beats?", "0.02")
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertGreater(adapter.output[-1].weight.grad.norm().item(), 0.)
        self.assertTrue(all(p.grad is None for m in (model.encoder, model.llm) for p in m.parameters()))
        torch.optim.AdamW(adapter.parameters(), lr=.001).step()
        self.assertFalse(torch.equal(before, adapter.output[-1].weight))

    def test_qwen35_forward_backward_generation(self):
        from transformers import Qwen3_5Config, Qwen3_5ForConditionalGeneration

        config = Qwen3_5Config(
            text_config=dict(vocab_size=64, hidden_size=32, intermediate_size=64,
                             num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
                             head_dim=8, layer_types=["linear_attention", "full_attention"],
                             linear_key_head_dim=8, linear_value_head_dim=8,
                             linear_num_key_heads=4, linear_num_value_heads=4,
                             pad_token_id=0, eos_token_id=1),
            vision_config=dict(depth=1, hidden_size=32, intermediate_size=64,
                               num_heads=4, out_hidden_size=32, num_position_embeddings=16))
        llm = Qwen3_5ForConditionalGeneration(config)
        model = BeatLLM(TinyEncoder(), RhythmAdapter({"transformer": 8}, 32, width=16,
                        heads=4, layers=1), llm, Tokenizer(), target_only_logits=True).eval()
        streams = model.encode(torch.randn(8, 4))
        loss = model(streams, "beats?", "0.02")
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertGreater(model.adapter.output[-1].weight.grad.norm().item(), 0.)
        self.assertTrue(all(p.grad is None for p in llm.parameters()))
        outputs = model.generate([model.prompt(streams, q) for q in ("beats?", "beat?")], 4)
        self.assertEqual(len(outputs), 2)
        self.assertTrue(all(1 <= len(r["raw_token_ids"]) <= 4 for r in outputs))

    def test_adapter_without_padding_mask(self):
        adapter = RhythmAdapter({"transformer": 8}, 16, width=16, heads=4, layers=1).eval()
        values = torch.randn(1, 8, 16)
        mask = torch.zeros(values.shape[:2], dtype=torch.bool)
        with torch.no_grad():
            torch.testing.assert_close(
                adapter.context(values), adapter.context(values, src_key_padding_mask=mask)
            )

    def test_tcn_adapter_preserves_stream_coordinates(self):
        frame_times = torch.arange(10, dtype=torch.float32) / 50
        streams = {
            "transformer": Stream(torch.randn(10, 8), frame_times),
            "grid": Stream(torch.randn(1, 5), frame_times[[5]]),
            "subgrid": Stream(torch.randn(2, 6), frame_times[[2, 9]]),
        }
        adapter = RhythmAdapter(
            {"transformer": 8, "grid": 5, "subgrid": 6},
            16,
            width=16,
            heads=4,
            layers=1,
            transformer_chunks=2,
            contextualizer="tcn",
        )

        frame, times, auxiliary, auxiliary_times = adapter(streams)
        self.assertEqual(frame.shape, (10, 16))
        self.assertEqual(auxiliary.shape, (3, 16))
        torch.testing.assert_close(times, frame_times)
        torch.testing.assert_close(
            auxiliary_times,
            torch.cat((streams["grid"].times, streams["subgrid"].times)),
        )

        model = BeatLLM(
            TinyEncoder(), adapter, TinyLM(), Tokenizer(), target_only_logits=True
        )
        loss = model(streams, "beats?", "0.02")
        loss.backward()
        self.assertTrue(
            all(parameter.grad is not None for parameter in adapter.parameters())
        )
        self.assertTrue(
            all(
                parameter.grad is None
                for module in (model.encoder, model.llm)
                for parameter in module.parameters()
            )
        )

    def test_coordinates_and_windows(self):
        ts = torch.arange(1500) / 50
        streams = {"transformer": Stream(ts[:, None], ts)}
        local = slice_features(streams, 4., 9.)["transformer"]
        self.assertEqual(len(local.values), 250)
        torch.testing.assert_close(local.times, torch.arange(250)/50)
        self.assertEqual(windows(30, length=30), [(0., 30., 0., 30.)])
        spans = windows(30)
        self.assertEqual(len(spans), 8)
        self.assertEqual(spans[0], (0., 5., 0., 4.5))
        self.assertEqual(spans[-1][-1], 30.)
        self.assertEqual([s[3] for s in spans[:-1]], [s[2] for s in spans[1:]])

    def test_labels_and_metrics(self):
        b = [.103, .6, 1.1, 1.6, 2.1]
        self.assertNotIn("joint_list", targets(b, None, 250))
        a = targets(b, [.103, 2.1], 250)
        self.assertEqual(a["beats_per_complete_bar"], "4")
        self.assertEqual(a["overall_tempo"], "120.0")
        self.assertEqual(parse_events(a["joint_list"], "joint_list", 5, True)[1], True)
        self.assertEqual(parse_events("0.03: DB", "joint_list", 5, True)[1], False)
        reference, prediction, tolerance = np.array([0., .1, .3]), np.array([.05, .14, .5]), .05
        old_matches = match_events(reference, prediction, tolerance + 1e-9)
        old_f1 = 2 * len(old_matches) / (len(reference) + len(prediction))
        scores = event_scores(reference, prediction, tolerance)
        self.assertEqual(scores["f1"], old_f1)
        self.assertEqual(scores["precision"], len(old_matches) / len(prediction))
        self.assertEqual(scores["recall"], len(old_matches) / len(reference))
        self.assertAlmostEqual(scores["mae_ms"], 45.)
        empty = event_scores([0.], [], .05)
        self.assertEqual((empty["f1"], empty["precision"], empty["recall"]), (0., 0., 0.))
        self.assertIsNone(empty["mae_ms"])
        self.assertEqual(event_scores([], [], .05)["f1"], 0.)
        excluded = tracking_scores([], [], None, "joint_list")
        self.assertIsNone(excluded["beat"])
        self.assertIsNone(excluded["downbeat"])
        beat_only = tracking_scores([], [0.], [], "joint_list")
        self.assertEqual(beat_only["beat"]["20"]["f1"], 0.)
        self.assertIsNone(beat_only["downbeat"])
        self.assertTrue(qa_scores("overall_tempo", "120.0", "120.4 BPM")["within_0_51_bpm"])


if __name__ == "__main__":
    unittest.main()
