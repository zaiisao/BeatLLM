"""Optional V2 posterior-semantic embedding mixtures."""
from __future__ import annotations

from dataclasses import dataclass
import torch.nn as nn
import torch
from torch import Tensor


@dataclass(frozen=True)
class SemanticTokenIds:
    rest: int = 37037
    beat: int = 21538
    one: int = 5059


def beat_downbeat_probabilities(joint_probabilities: Tensor) -> Tensor:
    """Marginalize official 280-state posteriors to [p_BG, p_B, p_DB].

    State index is `downbeat_index * 10 + beat_index`; triangular component
    states are mapped through the pinned upstream state semantics.
    """
    if joint_probabilities.shape[-1] != 280:
        raise ValueError("expected the official 280-state joint posterior")
    from ..encoders.explore_this import decode_joint_components
    components = decode_joint_components(joint_probabilities.device)
    is_beat = components["beat_phase"] == 1
    is_downbeat = (components["downbeat_phase"] == 1) & is_beat
    p_beat = joint_probabilities[..., is_beat].sum(-1)
    p_db = joint_probabilities[..., is_downbeat].sum(-1)
    p_bg = 1.0 - p_beat
    p_b = p_beat - p_db
    probs = torch.stack((p_bg, p_b, p_db), dim=-1)
    return probs / probs.sum(-1, keepdim=True).clamp_min(1e-12)


def semantic_embedding_mixture(probabilities: Tensor, embedding_layer,
                                token_ids: SemanticTokenIds = SemanticTokenIds()) -> Tensor:
    """Compute p_BG*REST + p_B*beat + p_DB*ONE using frozen native embeddings."""
    if probabilities.shape[-1] != 3:
        raise ValueError("expected final probability dimension [p_BG,p_B,p_DB]")
    ids = torch.tensor([token_ids.rest, token_ids.beat, token_ids.one],
                       device=probabilities.device)
    representatives = embedding_layer(ids).to(probabilities.dtype)
    return probabilities @ representatives


def verify_semantic_token_ids(tokenizer, ids: SemanticTokenIds = SemanticTokenIds()) -> dict:
    """Check the established strings remain single native tokens in this tokenizer."""
    result = {}
    for label, token_id in (("REST", ids.rest), ("beat", ids.beat), ("ONE", ids.one)):
        encoded = tokenizer(label, add_special_tokens=False)["input_ids"]
        result[label] = {"configured_id": int(token_id), "actual_ids": list(encoded),
                         "single_token_match": len(encoded) == 1 and int(encoded[0]) == token_id}
        if not result[label]["single_token_match"]:
            raise ValueError(f"semantic token {label!r} no longer matches tokenizer id {token_id}")
    return result


class NumericProbabilityProjection(nn.Linear):
    """Historical trainable Linear(3, hidden) semantic probability projection."""

    def __init__(self, hidden_size: int, *, device=None, dtype=None):
        super().__init__(3, hidden_size, device=device, dtype=dtype)

    @torch.no_grad()
    def initialize_scale_matched(self, probabilities: Tensor, semantic_vectors: Tensor) -> float:
        if semantic_vectors.ndim != 2 or semantic_vectors.shape[0] != 3:
            raise ValueError("semantic_vectors must be [3,hidden] for REST/beat/ONE")
        self.bias.zero_()
        initial = self(probabilities.float()).norm(dim=-1).mean().clamp_min(1e-8)
        target = (probabilities.to(semantic_vectors.dtype) @ semantic_vectors).float().norm(dim=-1).mean().clamp_min(1e-8)
        scale = float((target / initial).item())
        self.weight.mul_(scale)
        self.bias.mul_(scale)
        return scale


def semantic_slot_embeddings(mode: str, posterior: Tensor, embedding_layer,
                              projection: NumericProbabilityProjection | None = None,
                              token_ids: SemanticTokenIds = SemanticTokenIds()) -> Tensor:
    """Return neutral, numeric-projection, or native semantic mixture slots."""
    probabilities = beat_downbeat_probabilities(posterior)
    hidden = int(embedding_layer.weight.shape[-1])
    if mode == "neutral":
        return torch.zeros((*probabilities.shape[:-1], hidden), device=posterior.device,
                           dtype=embedding_layer.weight.dtype)
    if mode == "numeric":
        if projection is None:
            raise ValueError("numeric semantic mode requires its trainable projection")
        return projection(probabilities.to(projection.weight.dtype)).to(embedding_layer.weight.dtype)
    if mode == "mixture":
        return semantic_embedding_mixture(probabilities, embedding_layer, token_ids)
    raise ValueError(f"unknown semantic representation {mode!r}")

