import copy

import pytest
import torch
from torch import nn

pytest.importorskip("transformers")
from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5ForCausalLM


def _tiny_qwen():
    config = Qwen3_5TextConfig(
        vocab_size=97, hidden_size=32, intermediate_size=64,
        num_hidden_layers=1, num_attention_heads=4, num_key_value_heads=2,
        head_dim=8, linear_num_key_heads=4, linear_num_value_heads=4,
        linear_key_head_dim=8, linear_value_head_dim=8,
        layer_types=["full_attention"], max_position_embeddings=64,
        use_cache=False,
    )
    return Qwen3_5ForCausalLM(config)


def test_qwen_sparse_projection_preserves_loss_adapter_gradients_and_update():
    torch.manual_seed(7)
    base = _tiny_qwen().eval()
    features = torch.randn(1, 5, 8)
    target_ids = torch.randint(0, 97, (1, 3))
    adapter_template = nn.Linear(8, 32)
    max_logits_error = 0.0
    losses, adapters = [], []

    for target_only in (False, True):
        qwen = copy.deepcopy(base)
        qwen.requires_grad_(False)
        adapter = copy.deepcopy(adapter_template)
        prompt = adapter(features)
        target = qwen.get_input_embeddings()(target_ids).detach()
        sequence = torch.cat((prompt, target), dim=1)
        start = prompt.shape[1] - 1
        kwargs = {
            "inputs_embeds": sequence,
            "attention_mask": torch.ones(1, sequence.shape[1], dtype=torch.long),
            "use_cache": False,
        }
        if target_only:
            output_device = qwen.get_output_embeddings().weight.device
            kwargs["logits_to_keep"] = torch.arange(start, start + target_ids.shape[1],
                                                     device=output_device)
        logits = qwen(**kwargs).logits
        if not target_only:
            logits = logits[:, start:start + target_ids.shape[1]]
            full_logits = logits.detach()
        else:
            max_logits_error = (full_logits - logits.detach()).abs().max().item()
        loss = torch.nn.functional.cross_entropy(
            logits.float().reshape(-1, 97), target_ids.reshape(-1),
        )
        loss.backward()
        losses.append(loss.detach())
        adapters.append(adapter)

    torch.testing.assert_close(losses[0], losses[1], rtol=0, atol=1e-7)
    assert max_logits_error <= 1e-7
    for full_param, sparse_param in zip(adapters[0].parameters(), adapters[1].parameters()):
        torch.testing.assert_close(full_param.grad, sparse_param.grad, rtol=0, atol=1e-7)

    optimizers = [torch.optim.AdamW(adapter.parameters(), lr=1e-3) for adapter in adapters]
    for optimizer in optimizers:
        optimizer.step()
    for full_param, sparse_param in zip(adapters[0].parameters(), adapters[1].parameters()):
        torch.testing.assert_close(full_param, sparse_param, rtol=0, atol=1e-7)
