from __future__ import annotations

from types import SimpleNamespace
import re

import pytest
import torch

from musicllm.encoders.base import FeatureStream, MusicalFeatures


class TinyTokenizer:
    eos_token_id = 399
    pad_token_id = 399

    def __call__(self, text, add_special_tokens=False):
        if text.endswith(":"):
            return {"input_ids": [int(round(float(text[:-1]) * 50)) + 2]}
        return {"input_ids": [10 + (ord(c) % 50) for c in text[:8]]}

    def apply_chat_template(self, messages, tokenize=True, add_generation_prompt=True,
                            enable_thinking=False, **kwargs):
        return [3, 4, 5]

    def decode(self, ids, skip_special_tokens=True):
        return ""


class TinyLM(torch.nn.Module):
    def __init__(self, hidden=16, vocab=400):
        super().__init__()
        self.embedding = torch.nn.Embedding(vocab, hidden)
        self.output = torch.nn.Linear(hidden, vocab)
        self.config = SimpleNamespace(use_cache=True)

    def get_input_embeddings(self):
        return self.embedding

    def forward(self, inputs_embeds, attention_mask=None, return_dict=True, **kwargs):
        hidden = inputs_embeds.cumsum(dim=1)
        return SimpleNamespace(logits=self.output(hidden))


@pytest.fixture
def tiny_backbone():
    from musicllm.backbones.qwen import QwenBackbone
    lm = TinyLM()
    tokenizer = TinyTokenizer()
    backbone = QwenBackbone(lm, tokenizer, "tiny", "fixture", torch.float32)
    return backbone


@pytest.fixture
def tiny_features():
    torch.manual_seed(23)
    frames = 250
    frame_times = torch.arange(frames, dtype=torch.float32) / 50
    grid_times = torch.tensor([0.0, 1.0, 2.0, 3.0, 4.0])
    sub_times = torch.tensor([0.0, 0.02, 0.04, 0.06, 0.08])
    features = MusicalFeatures({
        "transformer": FeatureStream(torch.randn(1, frames, 1024), frame_times,
                                     name="transformer"),
        "grid": FeatureStream(torch.randn(1, len(grid_times), 101), grid_times,
                              name="grid"),
        "subgrid": FeatureStream(torch.randn(1, len(sub_times), 536), sub_times,
                                 torch.ones(1, len(sub_times), dtype=torch.bool), "subgrid"),
    }, 50.0, 5.0, schema_version="fixture.v1", encoder="fixture",
       metadata={"context_scope": "crop_local", "recording_id": "fixture/01"})
    return features

