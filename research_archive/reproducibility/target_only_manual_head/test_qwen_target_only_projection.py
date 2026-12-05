import copy

import torch
from torch import nn

import pytest
pytest.importorskip("transformers")
from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5ForCausalLM


def test_target_only_projection_preserves_causal_positions_and_eos():
    torch.manual_seed(7)
    config = Qwen3_5TextConfig(
        vocab_size=97, hidden_size=32, intermediate_size=64,
        num_hidden_layers=1, num_attention_heads=4, num_key_value_heads=2,
        head_dim=8, linear_num_key_heads=4, linear_num_value_heads=4,
        linear_key_head_dim=8, linear_value_head_dim=8,
        layer_types=["full_attention"], max_position_embeddings=64,
        use_cache=False,
    )
    qwen = Qwen3_5ForCausalLM(config).eval()
    qwen.requires_grad_(False)
    adapter_full = nn.Linear(8, 32)
    adapter_sparse = copy.deepcopy(adapter_full)
    features = torch.randn(1, 5, 8)
    eos_id = 0
    target_ids = torch.tensor([[11, 12, eos_id]])
    losses, grads = [], []
    expected = None
    for sparse, adapter in ((False, adapter_full), (True, adapter_sparse)):
        prompt = adapter(features)
        target_embeds = qwen.get_input_embeddings()(target_ids)
        sequence = torch.cat((prompt, target_embeds), dim=1)
        start = prompt.shape[1] - 1
        assert list(range(start, start + target_ids.shape[1])) == [4, 5, 6]
        kwargs = {"inputs_embeds": sequence,
                  "attention_mask": torch.ones(sequence.shape[:2], dtype=torch.long),
                  "use_cache": False}
        if sparse:
            output = qwen.model(inputs_embeds=sequence,
                                attention_mask=kwargs["attention_mask"],
                                return_dict=True)
            positions = torch.arange(start, start + target_ids.shape[1],
                                     device=output.last_hidden_state.device)
            logits = qwen.lm_head(output.last_hidden_state.index_select(1, positions))
        else:
            output = qwen(**kwargs)
            logits = output.logits[:, start:start + target_ids.shape[1], :]
        if expected is None:
            expected = logits.detach()
        else:
            torch.testing.assert_close(logits.detach(), expected, rtol=0, atol=1e-7)
        assert logits.shape[1] == target_ids.shape[1]
        assert target_ids[0, -1].item() == eos_id  # EOS is the final supervised target.
        loss = torch.nn.functional.cross_entropy(
            logits.float().reshape(-1, 97), target_ids.reshape(-1))
        loss.backward()
        losses.append(loss.detach())
        grads.append([p.grad.detach().clone() for p in adapter.parameters()])
    torch.testing.assert_close(losses[0], losses[1], rtol=0, atol=1e-7)
    for left, right in zip(*grads):
        torch.testing.assert_close(left, right, rtol=0, atol=1e-7)
