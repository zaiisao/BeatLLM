"""Focused unit tests for residual cross-attention retrieval and Arm B/C/D."""
import torch

from beatllm.adapters.multistream import FullResolutionRhythmAdapter
from beatllm.adapters.retrieval import ResidualCrossAttentionRetriever
from beatllm.representations.temporal import compose_question_first_embeddings


def test_adapter_post_context_fn_backward_compatible():
    adapter = FullResolutionRhythmAdapter(llm_dim=64, width=32, heads=4, layers=1)
    adapter.eval()
    t = torch.randn(1, 10, 1024)
    g = torch.randn(1, 5, 101)
    s = torch.randn(1, 6, 536)
    tt = torch.arange(10, dtype=torch.float32) * 0.02
    gt = torch.arange(5, dtype=torch.float32) * 0.04
    st = torch.arange(6, dtype=torch.float32) * 0.03
    out1, _, _ = adapter(t, g, s, tt, gt, st)
    out2, _, _ = adapter(t, g, s, tt, gt, st, post_context_fn=lambda c, v: c)
    assert torch.allclose(out1, out2)


def test_retriever_near_zero_init_and_nonzero_gradients():
    torch.manual_seed(0)
    retriever = ResidualCrossAttentionRetriever(width=32, heads=4, llm_dim=64)
    contextual = torch.randn(1, 20, 32, requires_grad=True)
    valid = torch.ones(1, 20, dtype=torch.bool)
    q_embeds = torch.randn(1, 7, 64)

    out, _ = retriever(contextual, valid, q_embeds)
    rel_diff = (out - contextual).norm() / contextual.norm()
    assert rel_diff < 0.02, f"initial residual perturbation too large: {rel_diff}"

    loss = (out ** 2).sum()
    loss.backward()
    zero_grad_params = [
        name for name, p in retriever.named_parameters()
        if p.grad is None or p.grad.abs().sum().item() == 0.0
    ]
    assert not zero_grad_params, f"parameters with zero gradient: {zero_grad_params}"


def test_arm_b_vs_arm_c_question_sensitivity():
    torch.manual_seed(1)
    retriever = ResidualCrossAttentionRetriever(width=32, heads=4, llm_dim=64)
    contextual = torch.randn(1, 20, 32)
    valid = torch.ones(1, 20, dtype=torch.bool)
    q1 = torch.randn(1, 5, 64)
    q2 = torch.randn(1, 8, 64)
    null_q = torch.zeros(1, 1, 64)

    out_c1, _ = retriever(contextual, valid, q1)
    out_c2, _ = retriever(contextual, valid, q2)
    assert not torch.allclose(out_c1, out_c2), "Arm C must depend on question"

    out_b1, _ = retriever(contextual, valid, null_q)
    out_b2, _ = retriever(contextual, valid, null_q)
    assert torch.allclose(out_b1, out_b2), "Arm B must be invariant when fed null token"


def test_question_first_composition_order():
    embed = torch.nn.Embedding(10, 16)
    musical = torch.ones(1, 4, 16) * 99.0
    prefix = torch.tensor([1, 2])
    suffix = torch.tensor([3, 4, 5])
    combined = compose_question_first_embeddings(musical, prefix, suffix, embed)
    assert combined.shape == (1, 9, 16)
    assert torch.allclose(combined[:, :2], embed(prefix.unsqueeze(0)))
    assert torch.allclose(combined[:, 2:6], musical)
    assert torch.allclose(combined[:, 6:], embed(suffix.unsqueeze(0)))
