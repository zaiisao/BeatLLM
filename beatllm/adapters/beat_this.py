"""Beat This! hidden-state adapter with the canonical BeatLLM dimensions."""
from __future__ import annotations

import torch
from torch import Tensor, nn


class BeatThisRhythmAdapter(nn.Module):
    """Two-layer 256-wide adapter for 50-Hz Beat This! states.

    `include_logits=False` is representation A. `True` concatenates the two
    native continuous head logits for representation B. Timestamp anchors are
    added by BeatLLM after this module, as in the Explore This path.
    """

    def __init__(self, include_logits: bool = False, input_dim: int = 512,
                 width: int = 256, heads: int = 8, layers: int = 2,
                 llm_dim: int = 4096):
        super().__init__()
        self.include_logits = include_logits
        self.input_projection = nn.Sequential(
            nn.LayerNorm(input_dim + (2 if include_logits else 0)),
            nn.Linear(input_dim + (2 if include_logits else 0), width),
        )
        self.time_projection = nn.Sequential(
            nn.Linear(32, width), nn.GELU(), nn.Linear(width, width)
        )
        block = nn.TransformerEncoderLayer(
            width, heads, width * 4, batch_first=True, norm_first=True,
            activation="gelu")
        self.context = nn.TransformerEncoder(block, layers,
                                             enable_nested_tensor=False)
        self.output = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, llm_dim))

    def forward(self, hidden: Tensor, times_s: Tensor,
                logits: Tensor | None = None) -> Tensor:
        if hidden.ndim != 3 or hidden.shape[-1] != 512:
            raise ValueError("Beat This hidden states must have shape [B,T,512]")
        if times_s.ndim == 1:
            times_s = times_s.unsqueeze(0).expand(hidden.shape[0], -1)
        if times_s.shape != hidden.shape[:2]:
            raise ValueError("Beat This timestamps must align with hidden states")
        if self.include_logits:
            if logits is None or logits.shape != (*hidden.shape[:2], 2):
                raise ValueError("logit variant requires aligned [B,T,2] beat/downbeat logits")
            hidden = torch.cat((hidden, logits.to(hidden.dtype)), dim=-1)
        elif logits is not None and logits.shape[:2] != hidden.shape[:2]:
            raise ValueError("optional logits must share hidden-state coordinates")
        x = self.input_projection(hidden)
        t = times_s.to(device=x.device, dtype=x.dtype)
        freq = torch.exp(torch.linspace(0, -8, 16, device=x.device, dtype=x.dtype))
        phase = t.unsqueeze(-1) * freq * (2 * torch.pi)
        x = x + self.time_projection(torch.cat((phase.sin(), phase.cos()), dim=-1))
        return self.output(self.context(x))
