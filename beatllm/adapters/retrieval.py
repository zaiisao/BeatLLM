"""Residual cross-attention retrieval module for BeatLLM."""
from __future__ import annotations

import torch
from torch import Tensor, nn


class ResidualCrossAttentionRetriever(nn.Module):
    """Lightweight residual cross-attention over contextualized 3-stream features.

    Computes ``h_tilde = h + alpha * f_theta(h, H, e_q)`` where ``h`` and ``H``
    are the time-indexed 3-stream contextualized representations (width 256)
    and ``e_q`` are ordered native Qwen question-token embeddings.

    When ``question_embeds`` is a constant null token (Arm B or null-question
    control), the module has the exact same parameter budget and computation
    graph without access to question content.
    """

    def __init__(self, width: int = 256, heads: int = 8, llm_dim: int = 4096,
                 init_alpha: float = 0.01, init_out_std: float = 0.01):
        super().__init__()
        self.width = width
        self.heads = heads
        self.llm_dim = llm_dim

        self.q_proj = nn.Sequential(
            nn.LayerNorm(llm_dim),
            nn.Linear(llm_dim, width),
        )
        self.q_pos_proj = nn.Sequential(
            nn.Linear(32, width),
            nn.GELU(),
            nn.Linear(width, width),
        )
        self.norm_h_q = nn.LayerNorm(width)
        self.norm_q = nn.LayerNorm(width)
        self.question_attn = nn.MultiheadAttention(width, heads, batch_first=True)

        self.norm_query = nn.LayerNorm(width)
        self.norm_kv = nn.LayerNorm(width)
        self.music_attn = nn.MultiheadAttention(width, heads, batch_first=True)

        self.out_proj = nn.Linear(width, width)
        nn.init.normal_(self.out_proj.weight, mean=0.0, std=init_out_std)
        nn.init.zeros_(self.out_proj.bias)

        self.alpha = nn.Parameter(torch.tensor(float(init_alpha)))

    def _positional_encoding(self, length: int, device: torch.device,
                             dtype: torch.dtype) -> Tensor:
        pos = torch.arange(length, device=device, dtype=dtype).unsqueeze(-1)
        freq = torch.exp(torch.linspace(0, -8, 16, device=device, dtype=dtype))
        phase = pos * freq
        pe = torch.cat((phase.sin(), phase.cos()), dim=-1)
        return self.q_pos_proj(pe).unsqueeze(0)

    def forward(
        self,
        contextual: Tensor,
        valid: Tensor,
        question_embeds: Tensor,
        *,
        return_weights: bool = False,
    ) -> tuple[Tensor, Tensor | None]:
        dtype = contextual.dtype
        q_tokens = self.q_proj(question_embeds.to(device=contextual.device, dtype=dtype))
        q_tokens = q_tokens + self._positional_encoding(
            q_tokens.shape[1], contextual.device, dtype,
        )
        q_norm = self.norm_q(q_tokens)
        q_cond, _ = self.question_attn(
            self.norm_h_q(contextual), q_norm, q_norm, need_weights=False,
        )
        query = self.norm_query(contextual + q_cond)
        kv = self.norm_kv(contextual)
        key_padding_mask = ~valid if valid is not None else None
        retrieved, weights = self.music_attn(
            query, kv, kv,
            key_padding_mask=key_padding_mask,
            need_weights=return_weights,
            average_attn_weights=True,
        )
        out = contextual + self.alpha * self.out_proj(retrieved)
        return out, (weights if return_weights else None)
