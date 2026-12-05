from types import SimpleNamespace

import torch
from torch import nn

from beatllm.backbones.qwen import QwenBackbone, generate
from beatllm.model import BeatLLM


class _Tokenizer:
    eos_token_id = 9
    pad_token_id = 0

    def decode(self, ids, skip_special_tokens=False):
        return "|".join(str(token) for token in ids if not (skip_special_tokens and token == 9))


class _Model:
    def generate(self, **kwargs):
        return torch.tensor([[3, 4, 9]])


def test_generation_preserves_legacy_and_raw_output_fields():
    backbone = QwenBackbone(_Model(), _Tokenizer(), "test", None, torch.float32)
    result = generate(backbone, torch.zeros(1, 5, 2), max_new_tokens=3)
    assert result["token_ids"] == [3, 4]
    assert result["raw_token_ids"] == [3, 4, 9]
    assert result["raw_text"] == "3|4"
    assert result["text"] == "3|4"
    assert result["eos"] is True
    assert result["truncated"] is False
    assert result["generated_tokens"] == 2


def test_selected_model_freezes_qwen_and_leaves_adapter_trainable():
    adapter = nn.Linear(2, 2)
    qwen = nn.Linear(2, 2)
    qwen.config = SimpleNamespace(use_cache=False)
    backbone = QwenBackbone(qwen, _Tokenizer(), "test", None, torch.float32)

    BeatLLM(adapter, backbone)

    assert all(not parameter.requires_grad for parameter in qwen.parameters())
    assert all(parameter.requires_grad for parameter in adapter.parameters())
    assert qwen.training is False
    assert qwen.config.use_cache is True
