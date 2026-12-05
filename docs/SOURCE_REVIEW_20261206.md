# BeatLLM source review — 2026-12-06

Complete current contents of the requested modules. Each file is included in full.

## `beatllm/model.py`

```python
"""Selected Explore This → adapter → timestamp anchors → frozen Qwen model."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
from torch import Tensor, nn

from .adapters.multistream import FullResolutionRhythmAdapter
from .backbones.qwen import QwenBackbone, generate as qwen_generate
from .encoders.base import MusicalFeatures
from .evaluation.controls import neutralize_features
from .representations.temporal import (
    AnchorConfig,
    chronological_latents_only,
    compose_question_embeddings,
    interleave_explicit_anchors,
)


@dataclass
class ModelInput:
    inputs_embeds: Tensor
    attention_mask: Tensor
    musical_token_count: int
    question_token_count: int


class BeatLLM(nn.Module):
    """Frozen musical encoder features, trainable adapter, and frozen Qwen."""

    def __init__(self, adapter: FullResolutionRhythmAdapter, backbone: QwenBackbone,
                 anchor_config: AnchorConfig = AnchorConfig(),
                 temporal_mode: str = "explicit_anchor",
                 anchor_embedding_mode: str = "native"):
        super().__init__()
        self.adapter = adapter
        self.backbone = backbone
        self.anchor_config = anchor_config
        if temporal_mode not in {"explicit_anchor", "chronological_latents"}:
            raise ValueError(f"unsupported temporal input mode {temporal_mode!r}")
        self.temporal_mode = temporal_mode
        if anchor_embedding_mode not in {"native", "constant_zero"}:
            raise ValueError(f"unsupported anchor embedding mode {anchor_embedding_mode!r}")
        self.neutral_anchor_token_id = None
        if anchor_embedding_mode == "constant_zero":
            zero_ids = backbone.tokenizer("0", add_special_tokens=False)["input_ids"]
            if len(zero_ids) != 1:
                raise ValueError("the neutral timestamp placeholder must tokenize to one token")
            self.neutral_anchor_token_id = int(zero_ids[0])
        self.backbone.freeze()

    def adapter_inputs(self, features: MusicalFeatures):
        features.validate()
        forbidden = {
            "beat_times_seconds", "beat_times_s", "beat_values", "beat_positions",
            "target_frames", "target_downbeat_frames", "ground_truth_events",
        }
        leaked = forbidden.intersection(features.metadata)
        for stream in features.streams.values():
            leaked.update(forbidden.intersection(stream.metadata))
        if leaked:
            raise ValueError(f"ground-truth event metadata must not be passed to the model: {sorted(leaked)}")
        stream_names = ("transformer", "grid", "subgrid")
        if any(name not in features.streams for name in stream_names):
            raise ValueError(f"Explore This adapter requires streams {stream_names}")
        if features.batch_size != 1:
            raise ValueError("explicit-anchor assembly currently processes one crop at a time")

        values, times = [], []
        for index, name in enumerate(stream_names):
            stream = features.streams[name]
            mask = stream.valid[0] if stream.valid is not None else torch.ones(
                stream.values.shape[1], dtype=torch.bool, device=stream.values.device)
            if index == 0:
                frame_count = int(mask.sum())
                expected_mask = torch.arange(mask.numel(), device=mask.device) < frame_count
                if not torch.equal(mask, expected_mask):
                    raise ValueError("native frame padding must be a contiguous suffix")
                expected_duration = frame_count / features.frame_rate_hz
                if abs(features.duration_s - expected_duration) > 1e-5:
                    raise ValueError(
                        "crop duration must equal the valid native-frame extent "
                        f"({features.duration_s:g}s != {frame_count}/"
                        f"{features.frame_rate_hz:g}Hz)"
                    )
            values.append(stream.values[:, mask].float())
            coordinates = stream.times_s if stream.times_s.ndim == 2 else stream.times_s[None]
            times.append(coordinates[:, mask].float())

        subgrid_mask = torch.ones_like(times[2], dtype=torch.bool)
        latents, _, _ = self.adapter(*values, *times, subgrid_mask=subgrid_mask)
        frame_count = values[0].shape[1]
        frame_latents = latents[0, :frame_count]
        auxiliary_latents = latents[0, frame_count:]
        auxiliary_times = torch.cat((times[1][0], times[2][0]))
        return frame_latents, times[0][0], auxiliary_latents, auxiliary_times

    def build_input(self, features: MusicalFeatures, question: str, *,
                    enable_thinking: bool = False, condition: str = "actual",
                    donor_features: MusicalFeatures | None = None) -> ModelInput:
        if condition == "donor":
            if donor_features is None:
                raise ValueError("donor condition requires donor_features")
            source = donor_features
        elif condition == "time_only_inputs":
            source = neutralize_features(features)
        elif condition in {"actual", "time_only"}:
            source = features
        else:
            raise ValueError(f"unknown musical-input condition {condition!r}")

        frame, frame_times, auxiliary, auxiliary_times = self.adapter_inputs(source)
        if condition == "time_only":
            frame, auxiliary = torch.zeros_like(frame), torch.zeros_like(auxiliary)
        if self.temporal_mode == "explicit_anchor":
            musical = interleave_explicit_anchors(
                frame, frame_times, auxiliary, auxiliary_times,
                self.backbone.tokenizer, self.backbone.embedding_layer, self.anchor_config,
                neutral_anchor_token_id=self.neutral_anchor_token_id,
            )
        else:
            musical = chronological_latents_only(
                frame, frame_times, auxiliary, auxiliary_times, self.anchor_config,
            )
        question_ids = self.backbone.chat_ids(
            [{"role": "user", "content": question}],
            enable_thinking=enable_thinking, add_generation_prompt=True,
        )
        combined = compose_question_embeddings(
            musical, question_ids, self.backbone.embedding_layer,
        )
        mask = torch.ones(combined.shape[:2], dtype=torch.long, device=combined.device)
        return ModelInput(combined, mask, musical.shape[1], question_ids.numel())

    def forward(self, features: MusicalFeatures, question: str,
                target_ids: Tensor | None = None, *, enable_thinking: bool = False,
                target_attention_mask: Tensor | None = None,
                condition: str = "actual",
                donor_features: MusicalFeatures | None = None,
                target_only_logits: bool = False) -> dict[str, Any]:
        """Return prompt output or ordinary autoregressive cross-entropy."""
        prompt = self.build_input(
            features, question, enable_thinking=enable_thinking,
            condition=condition, donor_features=donor_features,
        )
        if target_ids is None:
            if target_only_logits:
                raise ValueError("target-only logits require target IDs")
            output = self.backbone.model(
                inputs_embeds=prompt.inputs_embeds,
                attention_mask=prompt.attention_mask, return_dict=True,
            )
            return {"outputs": output, "model_input": prompt}

        if target_ids.ndim == 1:
            target_ids = target_ids.unsqueeze(0)
        if target_ids.shape[0] != prompt.inputs_embeds.shape[0]:
            raise ValueError("target batch does not match prompt")
        target_ids = target_ids.to(prompt.inputs_embeds.device)
        target_embeds = self.backbone.embedding_layer(target_ids)
        sequence = torch.cat((prompt.inputs_embeds, target_embeds), dim=1)
        target_mask = (
            torch.ones_like(target_ids, dtype=prompt.attention_mask.dtype)
            if target_attention_mask is None
            else target_attention_mask.to(
                device=prompt.attention_mask.device,
                dtype=prompt.attention_mask.dtype,
            )
        )
        attention = torch.cat((prompt.attention_mask, target_mask), dim=1)
        start = prompt.inputs_embeds.shape[1] - 1
        model_kwargs = {"inputs_embeds": sequence, "attention_mask": attention,
                        "return_dict": True}
        if target_only_logits:
            output_embeddings = self.backbone.model.get_output_embeddings()
            projection_device = output_embeddings.weight.device
            positions = torch.arange(
                start, start + target_ids.shape[1], device=projection_device,
            )
            model_kwargs["logits_to_keep"] = positions
        output = self.backbone.model(**model_kwargs)
        logits = (output.logits if target_only_logits else
                  output.logits[:, start:start + target_ids.shape[1], :])
        labels = target_ids.to(logits.device)
        if target_attention_mask is None:
            response_loss = torch.nn.functional.cross_entropy(
                logits.float().reshape(-1, logits.shape[-1]), labels.reshape(-1),
            )
        else:
            response_loss = torch.nn.functional.cross_entropy(
                logits.float().reshape(-1, logits.shape[-1]), labels.reshape(-1),
                reduction="none",
            )
            mask = target_attention_mask.to(response_loss.device).reshape(-1).float()
            response_loss = (response_loss * mask).sum() / mask.sum().clamp_min(1)
        return {"loss": response_loss, "response_loss": response_loss,
                "logits": logits, "outputs": output, "model_input": prompt}

    @torch.inference_mode()
    def generate(self, features: MusicalFeatures, question: str, *,
                 max_new_tokens: int = 256, enable_thinking: bool = False,
                 condition: str = "actual",
                 donor_features: MusicalFeatures | None = None,
                 **generation_kwargs) -> dict[str, Any]:
        prompt = self.build_input(
            features, question, enable_thinking=enable_thinking,
            condition=condition, donor_features=donor_features,
        )
        generated = qwen_generate(
            self.backbone, prompt.inputs_embeds,
            attention_mask=prompt.attention_mask,
            max_new_tokens=max_new_tokens, do_sample=False, **generation_kwargs,
        )
        generated.update({
            "input_tokens": prompt.inputs_embeds.shape[1],
            "musical_tokens": prompt.musical_token_count,
            "question_tokens": prompt.question_token_count,
        })
        return generated
```

## `beatllm/adapters/multistream.py`

```python
"""Checkpoint-compatible V2 full-resolution multistream adapter."""
from __future__ import annotations

import torch
from torch import Tensor, nn


class FullResolutionRhythmAdapter(nn.Module):
    """Historical 3,139,066-parameter V2 adapter.

    The module names and tensor shapes intentionally match the existing
    `FullResolutionRhythmAdapter` state dict. Inputs are Transformer, Grid,
    Subgrid streams with independent temporal coordinates. Output tokens remain
    grouped in that stream order; the anchor representation handles temporal
    interleaving after projection.
    """

    def __init__(self, transformer_dim: int = 1024, grid_dim: int = 101,
                 subgrid_dim: int = 536, llm_dim: int = 4096, width: int = 256,
                 heads: int = 8, layers: int = 2):
        super().__init__()
        if transformer_dim % 4:
            raise ValueError("transformer_dim must contain four equal upstream feature chunks")
        self.width = width
        self.transformer_layer_dim = transformer_dim // 4
        self.transformer_layer_norms = nn.ModuleList(
            nn.LayerNorm(self.transformer_layer_dim) for _ in range(4))
        self.transformer_proj = nn.Sequential(nn.LayerNorm(transformer_dim), nn.Linear(transformer_dim, width))
        self.grid_proj = nn.Sequential(nn.LayerNorm(grid_dim), nn.Linear(grid_dim, width))
        self.subgrid_proj = nn.Sequential(nn.LayerNorm(subgrid_dim), nn.Linear(subgrid_dim, width))
        self.stream_embedding = nn.Embedding(3, width)
        self.time_projection = nn.Sequential(nn.Linear(32, width), nn.GELU(), nn.Linear(width, width))
        block = nn.TransformerEncoderLayer(width, heads, width * 4, batch_first=True,
                                           norm_first=True, activation="gelu")
        self.context = nn.TransformerEncoder(block, layers, enable_nested_tensor=False)
        self.output = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, llm_dim))

    def forward(self, transformer: Tensor, grid: Tensor, subgrid: Tensor,
                transformer_times: Tensor, grid_times: Tensor, subgrid_times: Tensor,
                subgrid_mask: Tensor | None = None) -> tuple[Tensor, Tensor, Tensor]:
        streams = [transformer, grid, subgrid]
        times = [transformer_times, grid_times, subgrid_times]
        projections = [self.transformer_proj, self.grid_proj, self.subgrid_proj]
        outputs, coords, masks = [], [], []
        for i, (x, t, projection) in enumerate(zip(streams, times, projections)):
            if i == 0:
                chunks = x.split(self.transformer_layer_dim, dim=-1)
                if len(chunks) != 4:
                    raise RuntimeError(f"expected four transformer chunks, got {len(chunks)}")
                x = torch.cat([norm(chunk) for norm, chunk in zip(self.transformer_layer_norms, chunks)], dim=-1)
            x = projection(x) + self.stream_embedding.weight[i]
            t = t.to(device=x.device, dtype=x.dtype)
            if t.ndim == 1:
                t = t.unsqueeze(0).expand(x.shape[0], -1)
            if t.shape != x.shape[:2]:
                raise ValueError(f"stream {i} times {tuple(t.shape)} do not match features {tuple(x.shape[:2])}")
            freq = torch.exp(torch.linspace(0, -8, 16, device=x.device, dtype=x.dtype))
            phase = t.unsqueeze(-1) * freq * (2.0 * torch.pi)
            pe = torch.cat((phase.sin(), phase.cos()), dim=-1)
            x = x + self.time_projection(pe)
            outputs.append(x)
            coords.append(t)
            if i == 2 and subgrid_mask is not None:
                masks.append(subgrid_mask.bool())
            else:
                masks.append(torch.ones(x.shape[:2], dtype=torch.bool, device=x.device))
        features = torch.cat(outputs, dim=1)
        valid = torch.cat(masks, dim=1)
        contextual = self.context(features, src_key_padding_mask=~valid)
        return self.output(contextual), torch.cat(coords, dim=1), valid
```

## `beatllm/representations/temporal.py`

```python
"""Temporal layouts for musical tokens and native timestamp anchors."""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Callable

import torch
from torch import Tensor


@dataclass(frozen=True)
class AnchorConfig:
    frame_rate_hz: float = 50.0
    decimals: int = 2
    coordinate_version: str = "v2_crop_relative"

    def validate(self) -> None:
        if self.frame_rate_hz <= 0 or self.decimals < 0:
            raise ValueError("invalid timestamp-anchor configuration")
        if self.coordinate_version not in {
            "v2_crop_relative",
            "legacy_record_absolute",
            "legacy_v2_auxiliary_coordinates",
        }:
            raise ValueError(f"unsupported coordinate version {self.coordinate_version!r}")


def timestamp_text(frame: int, config: AnchorConfig) -> str:
    return f"{frame / config.frame_rate_hz:.{config.decimals}f}:"


@lru_cache(maxsize=32768)
def _cached_timestamp_ids(tokenizer, frame: int, frame_rate_hz: float,
                          decimals: int) -> tuple[int, ...]:
    text = f"{frame / frame_rate_hz:.{decimals}f}:"
    return tuple(tokenizer(text, add_special_tokens=False)["input_ids"])


def timestamp_token_ids(tokenizer, frame: int, config: AnchorConfig) -> list[int]:
    """Return cached native-tokenizer IDs for one frame timestamp."""
    try:
        hash(tokenizer)
    except TypeError:
        return tokenizer(timestamp_text(frame, config), add_special_tokens=False)["input_ids"]
    try:
        return list(_cached_timestamp_ids(tokenizer, frame, config.frame_rate_hz,
                                          config.decimals))
    except TypeError:
        # A custom cache key can still reject unusual tokenizer equality methods.
        return tokenizer(timestamp_text(frame, config), add_special_tokens=False)["input_ids"]


def _validate_temporal_inputs(
    frame_latents: Tensor,
    frame_times_s: Tensor,
    auxiliary_latents: Tensor,
    auxiliary_times_s: Tensor,
    config: AnchorConfig,
    semantic_latents: Tensor | None,
    semantic_times_s: Tensor | None,
) -> tuple[float, Tensor, Tensor | None]:
    config.validate()
    if frame_latents.ndim != 2 or auxiliary_latents.ndim != 2:
        raise ValueError("latents must be [N,H] for one excerpt")
    if frame_latents.shape[-1] != auxiliary_latents.shape[-1]:
        raise ValueError("frame and auxiliary latent widths differ")
    if frame_times_s.ndim != 1 or frame_times_s.numel() != frame_latents.shape[0]:
        raise ValueError("frame times must match frame latents")
    if auxiliary_times_s.ndim != 1 or auxiliary_times_s.numel() != auxiliary_latents.shape[0]:
        raise ValueError("auxiliary times must match auxiliary latents")
    if frame_latents.shape[0] == 0:
        raise ValueError("an excerpt must contain at least one frame latent")

    expected_times = torch.tensor(
        [i / config.frame_rate_hz for i in range(frame_latents.shape[0])],
        dtype=frame_times_s.dtype,
        device=frame_times_s.device,
    )
    if not torch.allclose(frame_times_s, expected_times, atol=1e-5, rtol=0):
        raise ValueError("frame coordinates must agree with the configured crop frame rate")
    duration_s = frame_latents.shape[0] / config.frame_rate_hz

    if semantic_latents is None:
        if semantic_times_s is not None:
            raise ValueError("semantic times were supplied without semantic latents")
    else:
        if semantic_times_s is None or semantic_latents.ndim != 2 or semantic_times_s.ndim != 1:
            raise ValueError("semantic latents and one-dimensional times must be supplied together")
        if (semantic_times_s.numel() != semantic_latents.shape[0] or
                semantic_latents.shape[-1] != frame_latents.shape[-1]):
            raise ValueError("semantic positions and embedding widths do not align")
    return duration_s, auxiliary_times_s, semantic_times_s


def _semantic_mask(semantic_times_s: Tensor | None, duration_s: float,
                   frame_rate_hz: float) -> Tensor | None:
    if semantic_times_s is None:
        return None
    times = semantic_times_s.to(torch.float64)
    mask = (times >= 0) & (times < duration_s)
    aligned_frames = torch.round(times[mask] * frame_rate_hz)
    if torch.any((aligned_frames / frame_rate_hz - times[mask]).abs() > 1e-4):
        raise ValueError("semantic slots must align to exact timestamp anchors")
    return mask


def _timestamp_embeddings(frame_count: int, tokenizer, embed_tokens: Callable[[Tensor], Tensor],
                          config: AnchorConfig, device: torch.device,
                          neutral_anchor_token_id: int | None) -> tuple[Tensor, Tensor]:
    groups = [timestamp_token_ids(tokenizer, frame, config) for frame in range(frame_count)]
    token_ids = [token_id for group in groups for token_id in group]
    token_tensor = torch.tensor(token_ids, dtype=torch.long, device=device)
    if neutral_anchor_token_id is not None:
        token_tensor.fill_(neutral_anchor_token_id)
    embeddings = embed_tokens(token_tensor)
    frame_indices = torch.repeat_interleave(
        torch.arange(frame_count, device=device),
        torch.tensor([len(group) for group in groups], dtype=torch.long, device=device),
    )
    frame_coordinates = torch.tensor(
        [i / config.frame_rate_hz for i in range(frame_count)],
        dtype=torch.float64,
        device=device,
    )
    return embeddings, frame_coordinates.index_select(0, frame_indices)


def _stable_temporal_concat(content_groups: list[Tensor],
                            coordinate_groups: list[Tensor]) -> Tensor:
    """Sort by time while retaining each group's historical tie priority."""
    content = torch.cat(content_groups, dim=0)
    coordinates = torch.cat([times.to(dtype=torch.float64) for times in coordinate_groups])
    order = torch.argsort(coordinates, stable=True)
    return content.index_select(0, order).unsqueeze(0)


def interleave_explicit_anchors(
    frame_latents: Tensor,
    frame_times_s: Tensor,
    auxiliary_latents: Tensor,
    auxiliary_times_s: Tensor,
    tokenizer,
    embed_tokens: Callable[[Tensor], Tensor],
    config: AnchorConfig = AnchorConfig(),
    semantic_latents: Tensor | None = None,
    semantic_times_s: Tensor | None = None,
    neutral_anchor_token_id: int | None = None,
) -> Tensor:
    """Assemble native timestamp anchors, frame latents, and auxiliary tokens.

    Both timestamp tokens and frame latents receive the Python coordinate
    ``i / frame_rate_hz``.  Their distinct tie priority keeps timestamp tokens
    before the frame latent; Grid, Subgrid, then semantic tokens follow.  Stable
    sorting preserves the original float32 auxiliary coordinate values.
    """
    duration_s, auxiliary_times_s, semantic_times_s = _validate_temporal_inputs(
        frame_latents, frame_times_s, auxiliary_latents, auxiliary_times_s,
        config, semantic_latents, semantic_times_s,
    )
    auxiliary_coordinates = auxiliary_times_s
    if config.coordinate_version == "legacy_v2_auxiliary_coordinates":
        if auxiliary_latents.shape[0] > frame_times_s.shape[0]:
            raise ValueError("legacy V2 coordinates only support fewer auxiliary than frame latents")
        auxiliary_coordinates = frame_times_s[:auxiliary_latents.shape[0]]

    # Preserve the historical -1e-6 tolerance and strict duration margin.
    # Preserve the anchored path's historical tensor-dtype boundary tests.
    auxiliary_mask = ((auxiliary_coordinates >= -1e-6) &
                      (auxiliary_coordinates < duration_s - 1e-9))
    semantic_mask = _semantic_mask(semantic_times_s, duration_s, config.frame_rate_hz)
    anchor_embeddings, anchor_times = _timestamp_embeddings(
        frame_latents.shape[0], tokenizer, embed_tokens, config,
        frame_latents.device, neutral_anchor_token_id,
    )
    frame_times = torch.tensor(
        [i / config.frame_rate_hz for i in range(frame_latents.shape[0])],
        dtype=torch.float64,
        device=frame_latents.device,
    )
    content_groups = [anchor_embeddings, frame_latents]
    coordinate_groups = [anchor_times, frame_times]

    content_groups.append(auxiliary_latents[auxiliary_mask])
    coordinate_groups.append(auxiliary_coordinates[auxiliary_mask])
    if semantic_latents is not None:
        content_groups.append(semantic_latents[semantic_mask])
        coordinate_groups.append(semantic_times_s[semantic_mask])
    return _stable_temporal_concat(content_groups, coordinate_groups)


def chronological_latents_only(
    frame_latents: Tensor,
    frame_times_s: Tensor,
    auxiliary_latents: Tensor,
    auxiliary_times_s: Tensor,
    config: AnchorConfig = AnchorConfig(),
    semantic_latents: Tensor | None = None,
    semantic_times_s: Tensor | None = None,
) -> Tensor:
    """Chronologically order projected content tokens without text anchors."""
    duration_s, auxiliary_times_s, semantic_times_s = _validate_temporal_inputs(
        frame_latents, frame_times_s, auxiliary_latents, auxiliary_times_s,
        config, semantic_latents, semantic_times_s,
    )
    auxiliary_for_bounds = auxiliary_times_s.to(torch.float64)
    auxiliary_mask = (auxiliary_for_bounds >= 0) & (auxiliary_for_bounds < duration_s)
    semantic_mask = _semantic_mask(semantic_times_s, duration_s, config.frame_rate_hz)
    content_groups = [frame_latents, auxiliary_latents[auxiliary_mask]]
    coordinate_groups = [frame_times_s, auxiliary_times_s[auxiliary_mask]]
    if semantic_latents is not None:
        content_groups.append(semantic_latents[semantic_mask])
        coordinate_groups.append(semantic_times_s[semantic_mask])
    return _stable_temporal_concat(content_groups, coordinate_groups)


def compose_question_embeddings(musical_embeddings: Tensor, question_ids: Tensor,
                                embed_tokens: Callable[[Tensor], Tensor]) -> Tensor:
    """Append chat-template question embeddings after all musical tokens."""
    if musical_embeddings.ndim != 3 or question_ids.ndim not in {1, 2}:
        raise ValueError("expected musical [1,L,H] and question token IDs")
    if question_ids.ndim == 1:
        question_ids = question_ids.unsqueeze(0)
    if question_ids.shape[0] != musical_embeddings.shape[0]:
        raise ValueError("question and musical batches differ")
    question_embeddings = embed_tokens(question_ids.to(musical_embeddings.device))
    return torch.cat((musical_embeddings.to(question_embeddings.dtype), question_embeddings), dim=1)
```

## `beatllm/backbones/qwen.py`

```python
"""Hugging Face Qwen tokenizer, model loading, and native chat formatting."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch


@dataclass
class QwenBackbone:
    model: Any
    tokenizer: Any
    model_id: str
    revision: str | None
    dtype: torch.dtype

    @property
    def embedding_layer(self):
        return self.model.get_input_embeddings()

    @property
    def eos_token_id(self) -> int:
        return int(self.tokenizer.eos_token_id)

    def chat_ids(self, messages: list[dict[str, str]], *, enable_thinking: bool = False,
                 add_generation_prompt: bool = True, **template_kwargs) -> torch.Tensor:
        ids = self.tokenizer.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=add_generation_prompt,
            enable_thinking=enable_thinking, **template_kwargs)
        if hasattr(ids, "input_ids"):
            ids = ids.input_ids
        return torch.as_tensor(ids, dtype=torch.long).flatten()

    def freeze(self) -> None:
        self.model.requires_grad_(False)
        self.model.eval()
        self.model.config.use_cache = True


def load_qwen(model_id: str = "Qwen/Qwen3.5-9B", revision: str | None = None,
              dtype: str = "bfloat16", device_map: str | dict[str, int] = "auto",
              local_files_only: bool = False, **kwargs) -> QwenBackbone:
    """Load with Hugging Face Transformers; no model code is duplicated here."""
    try:
        from transformers import AutoModelForMultimodalLM, AutoTokenizer
    except ImportError as exc:
        raise RuntimeError("Install BeatLLM with the [qwen] extra") from exc
    torch_dtype = getattr(torch, dtype)
    tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision,
                                              local_files_only=local_files_only)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForMultimodalLM.from_pretrained(
        model_id, revision=revision, dtype=torch_dtype, device_map=device_map,
        local_files_only=local_files_only, **kwargs)
    model.requires_grad_(False)
    model.eval()
    return QwenBackbone(model, tokenizer, model_id, revision, torch_dtype)


def decode_generation(backbone: QwenBackbone, generated: torch.Tensor,
                      max_new_tokens: int) -> dict[str, Any]:
    """Normalize Hugging Face generation output and preserve raw and parsed text."""
    ids = (generated[0, -max_new_tokens:].tolist() if generated.ndim == 2
           else generated[-max_new_tokens:].tolist())
    eos = backbone.eos_token_id in ids
    content_ids = ids[:ids.index(backbone.eos_token_id)] if eos else ids
    return {
        "raw_token_ids": ids,
        "raw_text": backbone.tokenizer.decode(content_ids, skip_special_tokens=False),
        "token_ids": content_ids,
        "text": backbone.tokenizer.decode(content_ids, skip_special_tokens=True).strip(),
        "eos": eos,
        "truncated": not eos and len(ids) >= max_new_tokens,
        "generated_tokens": len(content_ids),
    }


def generate(backbone: QwenBackbone, inputs_embeds: torch.Tensor,
             attention_mask: torch.Tensor | None = None, max_new_tokens: int = 256,
             do_sample: bool = False, **kwargs) -> dict[str, Any]:
    """Generate and decode once, retaining fields used by existing callers."""
    if max_new_tokens <= 0:
        raise ValueError("max_new_tokens must be positive")
    generated = backbone.model.generate(
        inputs_embeds=inputs_embeds, attention_mask=attention_mask,
        max_new_tokens=max_new_tokens, do_sample=do_sample,
        eos_token_id=backbone.eos_token_id,
        pad_token_id=backbone.tokenizer.pad_token_id, **kwargs)
    return decode_generation(backbone, generated, max_new_tokens)
```

## `beatllm/encoders/explore_this.py`

```python
"""Frozen Explore This integration with V1 and corrected V2 features.

Explore This itself lives in a pinned upstream submodule. This module only
contains the feature hooks and adapter-facing transformations required by the
historical BeatLLM experiments.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import sys
import inspect
from typing import Literal

import torch
from torch import Tensor, nn

from .base import FeatureStream, MusicalFeatures


@dataclass
class ExploreThisStreams:
    transformer_layers: Tensor
    pre_grid: Tensor
    grid_features: Tensor
    grid_head_features: Tensor
    grid_probabilities: Tensor
    grid_frequencies_hz: Tensor
    grid_phase_sincos: Tensor
    grid_times_s: Tensor
    subgrid_hidden: Tensor
    subgrid_logits: Tensor
    subgrid_probabilities: Tensor
    subgrid_mask: Tensor
    beat_frequency_hz: Tensor
    beat_frequency_log_derivative: Tensor
    derivative_reliable: Tensor


_UPSTREAM_ROOT: Path | None = None


def _upstream_import_path(path: Path | None = None) -> None:
    global _UPSTREAM_ROOT
    default_root = Path(__file__).resolve().parents[2] / "external" / "explore-this"
    root = path or _UPSTREAM_ROOT or default_root
    if not (root / "explore_this").is_dir():
        if _UPSTREAM_ROOT is not None and str(_UPSTREAM_ROOT) in sys.path:
            return
        raise FileNotFoundError(f"Explore This submodule not initialized at {root}")
    _UPSTREAM_ROOT = root
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))


def load_explore_this(checkpoint: str | Path, device: str | torch.device = "cpu",
                      source_root: str | Path | None = None):
    """Load an official Lightning checkpoint without altering its state."""
    _upstream_import_path(Path(source_root) if source_root else None)
    from explore_this.model.beat_tracker import ExploreThis

    ckpt = torch.load(checkpoint, map_location="cpu", weights_only=False)
    h = ckpt["hyper_parameters"]
    keys = ("spect_dim", "transformer_dim", "ff_mult", "n_layers", "head_dim",
            "stem_dim", "dropout", "partial_transformers", "grid_window_size",
            "grid_min_freq", "grid_bins_per_octave", "grid_pred_prob_spread",
            "grid_half_crossfade_frames", "subgrid_transformer_layers",
            "max_subgrid_meter", "max_subgrid_downbeat_meter")
    parameters = inspect.signature(ExploreThis).parameters
    kwargs = {key: h[key] if key in h else parameters[key].default for key in keys}
    missing = [key for key, value in kwargs.items()
               if value is inspect.Parameter.empty]
    if missing:
        raise ValueError(f"checkpoint lacks required Explore This architecture settings: {missing}")
    model = ExploreThis(**kwargs).eval()
    state = {key.removeprefix("model."): value for key, value in ckpt["state_dict"].items()
             if key.startswith("model.")}
    model.load_state_dict(state, strict=True)
    model.requires_grad_(False)
    model.to(device)
    return model, ckpt


def _v1_beat_features(model, grid_features: Tensor, subgrid_probabilities: Tensor,
                      subgrid_mask: Tensor, frame_rate_hz: float):
    """Historical V1 derivation; retained only for legacy checkpoint replay."""
    batch, windows, bins, _ = grid_features.shape
    device, dtype = grid_features.device, grid_features.dtype
    gp = torch.softmax(grid_features[..., 0], dim=-1)
    adjustment = 1.0 + torch.sigmoid(grid_features[..., 1]) * (model.grid_processor.bin_size - 1)
    base = model.grid_processor.bin_minimums.to(device=device, dtype=dtype)
    ftatum = base[None, None, :] * adjustment * frame_rate_hz
    log_ftatum = (gp * ftatum.clamp_min(1e-8).log()).sum(-1)
    from explore_this.model.grid_space_embedding import get_state
    state = get_state(torch.arange(subgrid_probabilities.shape[-1], device=device))
    meter = state[:, 0].to(subgrid_probabilities.dtype)
    pmeter = torch.stack([subgrid_probabilities[..., meter == m].sum(-1)
                          for m in range(1, int(meter.max().item()) + 1)], dim=-1)
    grid_t = (torch.arange(windows, device=device, dtype=dtype) * model.grid_processor.window_size
              + model.grid_processor.window_size / 2) / frame_rate_hz
    frame_t = torch.arange(subgrid_probabilities.shape[1], device=device, dtype=dtype) / frame_rate_hz
    dist = (frame_t[None, :, None] - grid_t[None, None, :]).abs()
    dist = dist.masked_fill(~subgrid_mask.bool()[:, :, None], float("inf"))
    nearest = dist.argmin(1)
    pmeter_w = pmeter.gather(1, nearest[..., None].expand(-1, -1, pmeter.shape[-1]))
    valid = subgrid_mask.bool().gather(1, nearest)
    meter_values = torch.arange(1, pmeter.shape[-1] + 1, device=device, dtype=dtype)
    log_meter = (pmeter_w * meter_values.log()).sum(-1)
    fbeat_log = log_ftatum - log_meter
    fbeat = fbeat_log.exp()
    dt = model.grid_processor.window_size / frame_rate_hz
    derivative = torch.zeros_like(fbeat_log)
    if windows > 1:
        derivative[:, 0] = (fbeat_log[:, 1] - fbeat_log[:, 0]) / dt
        derivative[:, -1] = (fbeat_log[:, -1] - fbeat_log[:, -2]) / dt
    if windows > 2:
        derivative[:, 1:-1] = (fbeat_log[:, 2:] - fbeat_log[:, :-2]) / (2 * dt)
    h = -(pmeter_w.clamp_min(1e-8).log() * pmeter_w).sum(-1)
    reliable = valid & (pmeter_w.max(-1).values >= 0.55) & (h <= 0.9)
    switch = pmeter_w.argmax(-1)[:, 1:] != pmeter_w.argmax(-1)[:, :-1]
    unsupported = switch & ((log_ftatum[:, 1:] - log_ftatum[:, :-1]
                             - (log_meter[:, 1:] - log_meter[:, :-1])).abs() > 0.18)
    reliable[:, 1:] &= ~unsupported
    reliable[:, :-1] &= ~unsupported
    return fbeat, derivative, reliable, gp, ftatum, grid_t


def decode_joint_components(device: torch.device, dtype: torch.dtype = torch.float32,
                            beat_meter_max: int = 4, downbeat_meter_max: int = 7):
    """Decode the upstream rectangular state index into component states."""
    _upstream_import_path()
    from explore_this.model.grid_space_embedding import get_state, space_size
    beat_space = space_size(beat_meter_max)
    n = beat_space * space_size(downbeat_meter_max)
    combined = torch.arange(n, device=device)
    db_index = torch.div(combined, beat_space, rounding_mode="floor")
    beat_index = combined - db_index * beat_space
    beat = get_state(beat_index)
    downbeat = get_state(db_index)
    return {"beat_index": beat_index, "downbeat_index": db_index,
            "beat_meter": beat[:, 0], "beat_phase": beat[:, 1],
            "downbeat_meter": downbeat[:, 0], "downbeat_phase": downbeat[:, 1]}


def marginalize_joint(probabilities: Tensor, beat_meter_max: int = 4,
                      downbeat_meter_max: int = 7):
    """Return normalized marginals over beat/downbeat state and meter."""
    states = decode_joint_components(probabilities.device, probabilities.dtype,
                                     beat_meter_max, downbeat_meter_max)
    beat_space = beat_meter_max * (beat_meter_max + 1) // 2
    downbeat_space = downbeat_meter_max * (downbeat_meter_max + 1) // 2
    p_beat_state = torch.stack([probabilities[..., states["beat_index"] == i].sum(-1)
                                for i in range(beat_space)], -1)
    p_downbeat_state = torch.stack([probabilities[..., states["downbeat_index"] == i].sum(-1)
                                    for i in range(downbeat_space)], -1)
    p_beat_meter = torch.stack([probabilities[..., states["beat_meter"] == m].sum(-1)
                                for m in range(1, beat_meter_max + 1)], -1)
    p_downbeat_meter = torch.stack([probabilities[..., states["downbeat_meter"] == m].sum(-1)
                                    for m in range(1, downbeat_meter_max + 1)], -1)
    return p_beat_state, p_downbeat_state, p_beat_meter, p_downbeat_meter


def _v2_beat_features(grid_probabilities: Tensor, grid_frequencies_hz: Tensor,
                      joint_probabilities: Tensor, grid_times_s: Tensor,
                      subgrid_times_s: Tensor, subgrid_mask: Tensor):
    """Corrected V2 factorized beat-Hz, derivative, and reliability features."""
    device, dtype = grid_probabilities.device, grid_probabilities.dtype
    gp = grid_probabilities / grid_probabilities.sum(-1, keepdim=True).clamp_min(1e-12)
    pj = joint_probabilities / joint_probabilities.sum(-1, keepdim=True).clamp_min(1e-12)
    _, _, pbeatmeter, _ = marginalize_joint(pj)
    if grid_times_s.ndim == 1:
        grid_times_s = grid_times_s.unsqueeze(0).expand(grid_probabilities.shape[0], -1)
    if subgrid_times_s.ndim == 1:
        subgrid_times_s = subgrid_times_s.unsqueeze(0).expand(joint_probabilities.shape[0], -1)
    delta = (grid_times_s[:, :, None] - subgrid_times_s[:, None, :]).abs()
    delta = delta.masked_fill(~subgrid_mask[:, None, :].bool(), float("inf"))
    nearest = delta.argmin(-1)
    valid = subgrid_mask.bool().any(-1, keepdim=True).expand(-1, grid_times_s.shape[1])
    pbeat = pbeatmeter.gather(1, nearest[..., None].expand(-1, -1, pbeatmeter.shape[-1]))
    pbeat = pbeat / pbeat.sum(-1, keepdim=True).clamp_min(1e-12)
    meter_values = torch.arange(1, pbeat.shape[-1] + 1, device=device, dtype=dtype)
    log_tbeat = (pbeat * meter_values.log()).sum(-1)
    log_ftatum = (gp * grid_frequencies_hz.clamp_min(1e-8).log()).sum(-1)
    log_fbeat = log_ftatum - log_tbeat
    fbeat = log_fbeat.exp()
    derivative = torch.zeros_like(log_fbeat)
    for b in range(log_fbeat.shape[0]):
        for i in range(log_fbeat.shape[1]):
            if not valid[b, i]:
                continue
            left = i - 1 if i > 0 and valid[b, i - 1] else None
            right = i + 1 if i + 1 < log_fbeat.shape[1] and valid[b, i + 1] else None
            if left is not None and right is not None:
                derivative[b, i] = (log_fbeat[b, right] - log_fbeat[b, left]) / (
                    grid_times_s[b, right] - grid_times_s[b, left]).clamp_min(1e-8)
            elif right is not None:
                derivative[b, i] = (log_fbeat[b, right] - log_fbeat[b, i]) / (
                    grid_times_s[b, right] - grid_times_s[b, i]).clamp_min(1e-8)
            elif left is not None:
                derivative[b, i] = (log_fbeat[b, i] - log_fbeat[b, left]) / (
                    grid_times_s[b, i] - grid_times_s[b, left]).clamp_min(1e-8)
    h_grid = -(gp.clamp_min(1e-12).log() * gp).sum(-1)
    h_meter = -(pbeat.clamp_min(1e-12).log() * pbeat).sum(-1)
    c_grid = (1 - h_grid / torch.log(torch.tensor(float(gp.shape[-1]), device=device, dtype=dtype))).clamp(0, 1)
    c_meter = (1 - h_meter / torch.log(torch.tensor(float(pbeat.shape[-1]), device=device, dtype=dtype))).clamp(0, 1)
    reliability = torch.sqrt(c_grid * c_meter) * valid.to(dtype)
    meter_map = pbeat.argmax(-1)
    if log_fbeat.shape[1] > 1:
        switch = meter_map[:, 1:] != meter_map[:, :-1]
        grid_delta = log_ftatum[:, 1:] - log_ftatum[:, :-1]
        meter_delta = log_tbeat[:, 1:] - log_tbeat[:, :-1]
        unsupported = switch & ((grid_delta - meter_delta).abs() > 0.18)
        reliability[:, 1:] *= (~unsupported).to(dtype)
        reliability[:, :-1] *= (~unsupported).to(dtype)
    derivative = torch.where(valid, derivative, torch.zeros_like(derivative))
    return fbeat, derivative, reliability


@torch.inference_mode()
def _forward_with_intermediates(model: nn.Module, spectrogram: Tensor):
    """Run upstream stages once and capture outputs consumed by BeatLLM."""
    captured: dict[str, object] = {"transformer_layers": [None] * len(model.transformer_blocks.layers)}
    handles = []

    for index, layer in enumerate(model.transformer_blocks.layers):
        def capture_residual(_module, inputs, output, index=index):
            captured["transformer_layers"][index] = output + inputs[0]

        handles.append(layer[1].register_forward_hook(capture_residual))

    def capture(name):
        def hook(_module, _inputs, output):
            captured[name] = output
        return hook

    handles.extend((
        model.transformer_blocks.register_forward_hook(capture("pre_grid")),
        model.grid_block.layers[2].register_forward_hook(capture("grid_head_features")),
        model.grid_block.layers[-1].register_forward_hook(capture("grid")),
        model.subgrid_block.transformer.register_forward_hook(capture("subgrid_hidden")),
        model.subgrid_block.final_projection.register_forward_hook(capture("subgrid_logits")),
    ))
    try:
        # These are the exact stages called by ExploreThis.forward. Calling
        # them directly keeps the needed native activation without building a
        # second, larger ModelOutput wrapper that repeats references to outputs.
        pre_grid = model.pre_grid_forward(spectrogram)
        grid = model.grid_forward(pre_grid)
        subgrid = model.subgrid_forward(pre_grid, grid)
    finally:
        for handle in handles:
            handle.remove()

    captured["transformer_layers"] = torch.cat(captured["transformer_layers"], dim=-1)
    captured["native_beat_activation"] = subgrid.b_activation
    return captured


@torch.inference_mode()
def extract_streams(model: nn.Module, spectrogram: Tensor, frame_rate_hz: float = 50.0,
                    version: Literal["v1", "v2"] = "v2", *,
                    intermediates=None) -> ExploreThisStreams:
    """Extract historical V1/V2 features from a single upstream forward pass."""
    if intermediates is None:
        intermediates = _forward_with_intermediates(model, spectrogram)
    layers = intermediates["transformer_layers"]
    pre_grid = intermediates["pre_grid"]
    grid_head_features = intermediates["grid_head_features"]
    grid = intermediates["grid"]
    subgrid_hidden = intermediates["subgrid_hidden"]
    subgrid_logits = intermediates["subgrid_logits"]
    full_grid = torch.cat((grid.mask[..., None].float(), grid.waves), dim=-1)
    subgrid_probabilities = torch.softmax(subgrid_logits, dim=-1)
    grid_times = (torch.arange(grid.features.shape[1], device=spectrogram.device,
                               dtype=pre_grid.dtype) * model.grid_processor.window_size
                  + model.grid_processor.window_size / 2) / frame_rate_hz
    subgrid_times = torch.arange(subgrid_probabilities.shape[1], device=spectrogram.device,
                                 dtype=pre_grid.dtype) / frame_rate_hz
    phase = grid.features[..., 2] * (2.0 * torch.pi)
    phase_sincos = torch.stack((phase.sin(), phase.cos()), dim=-1)
    if version == "v1":
        fbeat, derivative, reliable, gp, ftatum, grid_times = _v1_beat_features(
            model, grid.features, subgrid_probabilities, grid.mask, frame_rate_hz)
    elif version == "v2":
        gp = torch.softmax(grid.features[..., 0], dim=-1)
        adjustment = 1.0 + torch.sigmoid(grid.features[..., 1]) * (model.grid_processor.bin_size - 1)
        base = model.grid_processor.bin_minimums.to(device=grid.features.device, dtype=grid.features.dtype)
        ftatum = base[None, None, :] * adjustment * frame_rate_hz
        fbeat, derivative, reliable = _v2_beat_features(
            gp, ftatum, subgrid_probabilities, grid_times, subgrid_times, grid.mask)
    else:
        raise ValueError(f"unknown Explore This representation version {version!r}")
    return ExploreThisStreams(layers, pre_grid, grid.features, grid_head_features, gp,
                              ftatum, phase_sincos, grid_times.unsqueeze(0).expand(spectrogram.shape[0], -1),
                              subgrid_hidden, subgrid_logits, subgrid_probabilities, grid.mask,
                              fbeat, derivative, reliable)


def make_full_resolution_inputs(streams: ExploreThisStreams, frame_rate_hz: float = 50.0):
    """Construct the exact historical Transformer/Grid/Subgrid adapter inputs."""
    grid_prob = streams.grid_probabilities
    log_frequency = streams.grid_frequencies_hz.clamp_min(1e-6).log()
    bfeat = torch.stack((streams.beat_frequency_hz.clamp_min(1e-6).log(),
                         streams.beat_frequency_log_derivative,
                         streams.derivative_reliable.to(grid_prob.dtype)), dim=-1)
    grid = torch.cat((streams.grid_head_features, grid_prob, log_frequency,
                      streams.grid_phase_sincos.flatten(-2), bfeat), dim=-1)
    subgrid = torch.cat((streams.subgrid_probabilities, streams.subgrid_hidden), dim=-1)
    batch, frames = streams.pre_grid.shape[:2]
    frame_times = torch.arange(frames, device=streams.pre_grid.device,
                               dtype=streams.pre_grid.dtype) / frame_rate_hz
    frame_times = frame_times.unsqueeze(0).expand(batch, -1)
    transformer = torch.cat((streams.transformer_layers, streams.pre_grid), dim=-1)
    return (transformer, grid, subgrid, frame_times, streams.grid_times_s,
            frame_times, streams.subgrid_mask.bool())


class ExploreThisEncoder:
    """Thin wrapper for frozen Explore This spectrogram features."""

    def __init__(self, checkpoint: str | Path, device: str | torch.device = "cpu",
                 feature_version: Literal["v1", "v2"] = "v2",
                 upstream_root: str | Path | None = None):
        self.model, self.checkpoint = load_explore_this(checkpoint, device, upstream_root)
        self.device = torch.device(device)
        self.feature_version = feature_version

    @torch.inference_mode()
    def extract(self, log_mel: Tensor, frame_rate_hz: float = 50.0) -> MusicalFeatures:
        if log_mel.ndim == 2:
            log_mel = log_mel.unsqueeze(0)
        if log_mel.ndim != 3 or log_mel.shape[-1] != 128:
            raise ValueError("expected log-mel spectrogram [B,T,128]")
        log_mel = log_mel.to(self.device)
        intermediates = _forward_with_intermediates(self.model, log_mel)
        streams = extract_streams(
            self.model, log_mel, frame_rate_hz, self.feature_version,
            intermediates=intermediates,
        )
        transformer, grid, subgrid, ft, gt, st, subgrid_mask = make_full_resolution_inputs(streams, frame_rate_hz)
        features = MusicalFeatures({
            "transformer": FeatureStream(transformer, ft, name="transformer"),
            "grid": FeatureStream(grid, gt, name="grid"),
            "subgrid": FeatureStream(subgrid, st, subgrid_mask, "subgrid"),
        }, frame_rate_hz=frame_rate_hz, duration_s=log_mel.shape[1] / frame_rate_hz,
           schema_version=f"beatllm.explore_this.{self.feature_version}.v1",
           encoder="explore_this", metadata={"native_beat_activation": intermediates["native_beat_activation"],
                                               "feature_version": self.feature_version,
                                               "context_scope": "crop_local"})
        features.validate()
        return features
```

## `scripts/train.py`

```python
#!/usr/bin/env python3
"""Train the selected adapter with ordinary autoregressive cross-entropy."""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import torch

from _common import load_features_for_row, load_yaml, target_token_ids
from beatllm.adapters.multistream import FullResolutionRhythmAdapter
from beatllm.backbones.qwen import load_qwen
from beatllm.data.datasets import SEALED_CORPORA, read_jsonl
from beatllm.data.sampling import ManifestExampleSampler
from beatllm.model import BeatLLM
from beatllm.representations.temporal import AnchorConfig
from beatllm.tasks import row_question, row_target
from beatllm.training import (
    build_cosine_scheduler,
    build_optimizer,
    checkpoint_step,
    expected_manifest_position,
    resolve_update_window,
    load_checkpoint,
    save_checkpoint,
    sha256_file,
)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument(
        "--mode", choices=("weights_only", "exact_resume", "phase_continuation",
                           "s1_continuation"),
        help="weights_only starts fresh; exact_resume restores all run state; "
             "phase_continuation restores optimizer/sampler/RNG with a fresh schedule; "
             "s1_continuation reproduces the historical S1 optimizer-only restoration",
    )
    parser.add_argument("--checkpoint", type=Path, help="weights or exact-resume checkpoint")
    parser.add_argument("--resume", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--init", type=Path, help=argparse.SUPPRESS)
    return parser.parse_args()


def resolve_training_mode(args, training: dict) -> tuple[str, Path | None]:
    """Map legacy flags explicitly and reject ambiguous legacy config fields."""
    checkpoint = args.checkpoint
    mode = args.mode
    if args.resume is not None:
        if checkpoint is not None or args.init is not None or mode not in {None, "exact_resume"}:
            raise ValueError("--resume cannot be combined with another checkpoint or mode")
        checkpoint, mode = args.resume, "exact_resume"
    if args.init is not None:
        if checkpoint is not None or mode not in {None, "weights_only", "s1_continuation"}:
            raise ValueError("--init cannot be combined with another checkpoint mode")
        checkpoint = args.init
        mode = mode or "weights_only"

    legacy_resume_fields = {"resume_checkpoint", "resume_mode", "restore_optimizer_state"}
    if mode is None and any(key in training for key in legacy_resume_fields):
        raise ValueError(
            "legacy resume fields are ambiguous; pass --mode exact_resume or "
            "--mode s1_continuation with --checkpoint explicitly"
        )
    mode = mode or "weights_only"
    if mode in {"exact_resume", "phase_continuation", "s1_continuation"} and checkpoint is None:
        raise ValueError(f"--mode {mode} requires --checkpoint")
    if mode == "weights_only" and checkpoint is None and args.checkpoint is not None:
        raise ValueError("weights_only mode requires a checkpoint")
    return mode, checkpoint


def main():
    args = parse_args()
    cfg = load_yaml(args.config)
    data = cfg["data"]
    training = cfg["training"]
    model_cfg = cfg["model"]
    adapter_cfg = cfg["adapter"]
    mode, checkpoint_path = resolve_training_mode(args, training)

    manifest_path = Path(data["train_manifest"]).expanduser()
    rows = read_jsonl(manifest_path)
    if any(
        str(row.get("corpus", "")).lower() in SEALED_CORPORA
        or str(row.get("split", "")).lower() != "train"
        for row in rows
    ):
        raise ValueError("training manifest must contain training rows only; GTZAN is sealed")

    seed = int(training.get("seed", 271127))
    random.seed(seed)
    torch.manual_seed(seed)
    backbone = load_qwen(
        model_cfg["backbone"], revision=model_cfg.get("backbone_revision"),
        dtype=model_cfg.get("dtype", "bfloat16"),
        device_map=model_cfg.get("device_map", "auto"),
        local_files_only=bool(model_cfg.get("local_files_only", True)),
    )
    device = backbone.embedding_layer.weight.device
    hidden_size = int(backbone.model.config.hidden_size)
    adapter = FullResolutionRhythmAdapter(llm_dim=hidden_size, **adapter_cfg).to(device)
    representation = cfg.get("representation", {})
    anchor_config = AnchorConfig(
        frame_rate_hz=float(representation.get("frame_rate_hz", 50)),
        decimals=int(representation.get("timestamp_decimals", 2)),
        coordinate_version=representation.get("coordinate_version", "v2_crop_relative"),
    )
    model = BeatLLM(
        adapter, backbone, anchor_config,
        temporal_mode=representation.get("temporal", "explicit_anchor"),
        anchor_embedding_mode=representation.get("anchor_embedding_mode", "native"),
    )
    if training.get("qwen_activation_checkpointing", False):
        if not hasattr(backbone.model, "gradient_checkpointing_enable"):
            raise RuntimeError("this Qwen Transformers model does not expose gradient checkpointing")
        backbone.model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False},
        )
        backbone.model.config.use_cache = False

    sampler = ManifestExampleSampler(
        rows, seed=seed, corpus_weights=training.get("corpus_weights", {}),
        task_weights=training.get("task_weights", {}),
    )
    total_updates = int(training["total_updates"])
    schedule_updates = int(training.get("schedule_updates", total_updates))
    learning_rate = float(training.get("learning_rate", 2e-5))
    weight_decay = float(training.get("weight_decay", 0.01))
    warmup_updates = int(training.get("warmup_updates", 75))
    gradient_clip = float(training.get("gradient_clip", 1.0))
    fixed_schedule = bool(training.get("fixed_schedule", False))
    target_only_logits = bool(training.get("target_only_logits", False))
    if schedule_updates <= 0:
        raise ValueError("schedule_updates must be positive")

    optimizer = build_optimizer(
        adapter, learning_rate=learning_rate, weight_decay=weight_decay,
    )
    scheduler = build_cosine_scheduler(
        optimizer, warmup_updates=warmup_updates, total_updates=schedule_updates,
    )
    manifest_hash = sha256_file(manifest_path)
    resume_signature = {
        "manifest_sha256": manifest_hash,
        "total_updates": total_updates,
        "schedule_updates": schedule_updates,
        "warmup_updates": warmup_updates,
        "learning_rate": learning_rate,
        "weight_decay": weight_decay,
        "gradient_clip": gradient_clip,
        "fixed_schedule": fixed_schedule,
        "target_only_logits": target_only_logits,
        "qwen_activation_checkpointing": bool(
            training.get("qwen_activation_checkpointing", False)
        ),
        "seed": seed,
        "corpus_weights": training.get("corpus_weights", {}),
        "task_weights": training.get("task_weights", {}),
        "cache_root": data.get("cache_root"),
        "backbone": model_cfg["backbone"],
        "backbone_revision": model_cfg.get("backbone_revision"),
        "adapter": adapter_cfg,
        "representation": representation,
    }
    checkpoint_update = None
    phase_update_start = 0
    phase_manifest_start = 0
    if checkpoint_path is not None:
        payload = load_checkpoint(
            checkpoint_path, adapter=adapter, mode=mode,
            optimizer=optimizer if mode != "weights_only" else None,
            scheduler=scheduler if mode == "exact_resume" else None,
            sampler=sampler if mode in {"exact_resume", "phase_continuation"} else None,
            expected_signature=resume_signature if mode == "exact_resume" else None,
            manifest_sha256=manifest_hash if mode == "exact_resume" else None,
            map_location="cpu",
        )
        if mode == "exact_resume":
            checkpoint_update = checkpoint_step(payload)
            metadata = payload["metadata"]
            phase_update_start = int(metadata.get("phase_update_start", 0))
            phase_manifest_start = int(metadata.get("phase_manifest_start", 0))
            expected_position = expected_manifest_position(metadata, checkpoint_update)
            if fixed_schedule and sampler.manifest_position != expected_position:
                raise ValueError("saved manifest position does not match phase progress")
        elif mode in {"phase_continuation", "s1_continuation"}:
            checkpoint_update = checkpoint_step(
                payload, allow_legacy_step=(mode == "s1_continuation"),
            )
            phase_update_start = checkpoint_update
            phase_manifest_start = (
                sampler.manifest_position if mode == "phase_continuation" else 0
            )
            # The new phase gets its own schedule. The historical S1 mode
            # intentionally starts data/RNG fresh; phase_continuation resumes them.
            for group in optimizer.param_groups:
                group["lr"] = learning_rate
                group["initial_lr"] = learning_rate
            scheduler = build_cosine_scheduler(
                optimizer, warmup_updates=warmup_updates,
                total_updates=schedule_updates,
            )
    start_update, end_update = resolve_update_window(
        mode, checkpoint_update=checkpoint_update, total_updates=total_updates,
        schedule_updates=schedule_updates,
    )
    if fixed_schedule and sampler.manifest_position + (end_update - start_update) > len(rows):
        raise ValueError(
            f"fixed manifest has {len(rows)} rows but position {sampler.manifest_position} "
            f"plus {end_update - start_update} requested updates exceeds it"
        )

    output_dir = Path(cfg["paths"]["output_dir"]).expanduser()
    output_dir.mkdir(parents=True, exist_ok=True)
    log_path = output_dir / "train.jsonl"
    if mode != "exact_resume":
        if checkpoint_path is not None and checkpoint_path.resolve().parent == output_dir.resolve():
            raise ValueError("fresh-schedule modes require a new output_dir")
        if log_path.exists() or any(output_dir.glob("step-*.pt")):
            raise ValueError("fresh-schedule modes require an unused output_dir")
    model.backbone.model.eval()
    adapter.train()

    for update_step in range(start_update, end_update):
        if fixed_schedule:
            row = sampler.sample_index(sampler.manifest_position)
        else:
            row = sampler.sample()
        features = load_features_for_row(row, data.get("cache_root"), device=device)
        target_ids = target_token_ids(backbone.tokenizer, row_target(row), device)
        result = model(
            features, row_question(row), target_ids,
            target_only_logits=target_only_logits,
        )
        loss = result["loss"]
        if not torch.isfinite(loss):
            raise FloatingPointError(f"nonfinite CE at update {update_step + 1}")

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        gradient_norm = torch.nn.utils.clip_grad_norm_(adapter.parameters(), gradient_clip)
        if not torch.isfinite(gradient_norm):
            raise FloatingPointError(f"nonfinite gradient at update {update_step + 1}")
        optimizer.step()
        scheduler.step()

        record = {
            "update": update_step + 1,
            "loss": float(loss.detach()),
            "gradient_norm": float(gradient_norm),
            "recording_id": row["recording_id"],
            "task": row.get("task", "beat_list"),
            "start_frame": row.get("start_frame"),
            "example_id": row.get("example_id"),
            "manifest_index": sampler.manifest_position - 1 if fixed_schedule else None,
            "mode": mode,
        }
        with log_path.open("a") as stream:
            stream.write(json.dumps(record) + "\n")

        checkpoint_every = int(training.get("checkpoint_every", 250))
        if checkpoint_every <= 0:
            raise ValueError("checkpoint_every must be positive")
        if (update_step + 1) % checkpoint_every == 0 or update_step + 1 == end_update:
            save_checkpoint(
                output_dir / f"step-{update_step + 1:06d}.pt",
                adapter=adapter, update_step=update_step + 1,
                optimizer=optimizer, scheduler=scheduler, sampler=sampler,
                config=cfg,
                metadata={
                    "mode": mode,
                    "seed": seed,
                    "objective": "ordinary autoregressive CE",
                    "device": str(device),
                    "train_manifest_sha256": manifest_hash,
                    "resume_signature": resume_signature,
                    "phase_update_start": phase_update_start,
                    "phase_manifest_start": phase_manifest_start,
                },
            )


if __name__ == "__main__":
    main()
```

## `scripts/_common.py`

```python
"""Shared command helpers for config and prepared-example workflows."""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import torch
import yaml

from beatllm.data.features import load_features_for_row


def load_yaml(path: str | Path) -> dict[str, Any]:
    config = yaml.safe_load(Path(path).read_text()) or {}
    def expand(value):
        if isinstance(value, str):
            return os.path.expandvars(value)
        if isinstance(value, list):
            return [expand(x) for x in value]
        if isinstance(value, dict):
            return {k: expand(v) for k, v in value.items()}
        return value
    return expand(config)


def target_token_ids(tokenizer, text: str, device: torch.device) -> torch.Tensor:
    ids = tokenizer(text, add_special_tokens=False)["input_ids"]
    ids.append(int(tokenizer.eos_token_id))
    return torch.tensor(ids, dtype=torch.long, device=device).unsqueeze(0)


def write_jsonl(path: str | Path, rows: list[dict]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
```

## `beatllm/training.py`

```python
"""Adapter optimization and explicitly defined checkpoint modes."""
from __future__ import annotations

import hashlib
import os
from pathlib import Path
import random
import tempfile
from typing import Any

import numpy as np
import torch


def build_optimizer(adapter: torch.nn.Module, *, learning_rate: float,
                    weight_decay: float = 0.01):
    return torch.optim.AdamW(
        adapter.parameters(), lr=learning_rate, weight_decay=weight_decay,
    )


def build_cosine_scheduler(optimizer, *, warmup_updates: int, total_updates: int):
    if total_updates <= 0 or warmup_updates < 0:
        raise ValueError("invalid scheduler duration")
    try:
        from transformers import get_cosine_schedule_with_warmup
    except ImportError as exc:
        raise RuntimeError("Install transformers for the historical cosine schedule") from exc
    return get_cosine_schedule_with_warmup(optimizer, warmup_updates, total_updates)


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def rng_state() -> dict[str, Any]:
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(),
        "torch_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    }


def restore_rng_state(state: dict[str, Any]) -> None:
    required = {"python", "numpy", "torch_cpu", "torch_cuda"}
    if not required.issubset(state):
        raise ValueError(f"checkpoint RNG state is incomplete: {sorted(required - state.keys())}")
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch_cpu"])
    if state["torch_cuda"] is not None:
        if not torch.cuda.is_available():
            raise RuntimeError("checkpoint contains CUDA RNG state but CUDA is unavailable")
        torch.cuda.set_rng_state_all(state["torch_cuda"])


def resolve_update_window(mode: str, *, checkpoint_update: int | None,
                         total_updates: int, schedule_updates: int) -> tuple[int, int]:
    """Resolve global update bounds for resume and fresh-schedule modes.

    Exact resume keeps the run's global endpoint. Fresh-schedule modes run a
    complete new schedule after their global checkpoint step. Historical S1
    continuation maps checkpoint 2,000 plus a 4,000-step schedule to
    [2,000, 6,000).
    """
    if total_updates <= 0 or schedule_updates <= 0:
        raise ValueError("total_updates and schedule_updates must be positive")
    if mode not in {"weights_only", "exact_resume", "phase_continuation", "s1_continuation"}:
        raise ValueError(f"unknown training mode {mode!r}")
    if mode == "exact_resume":
        if checkpoint_update is None or checkpoint_update < 0:
            raise ValueError("exact resume requires a nonnegative checkpoint update")
        start, end = checkpoint_update, total_updates
    elif mode in {"phase_continuation", "s1_continuation"}:
        if checkpoint_update is None or checkpoint_update < 0:
            raise ValueError(f"{mode} requires a nonnegative checkpoint update")
        start, end = checkpoint_update, checkpoint_update + schedule_updates
    else:
        start, end = 0, schedule_updates
    if end > total_updates or start > end:
        raise ValueError(
            f"update window [{start}, {end}) exceeds configured total_updates={total_updates}"
        )
    if mode == "s1_continuation" and end != total_updates:
        raise ValueError("historical S1 continuation schedule must end at total_updates")
    return start, end


def checkpoint_step(payload: dict[str, Any], *, allow_legacy_step: bool = False) -> int:
    """Read a saved optimizer-update counter, with explicit legacy opt-in.

    Exact resume uses only ``update_step``. The historical S1 phase format used
    ``step``; callers may allow it only for the audited S1 continuation mode.
    Presentation counts are never a fallback.
    """
    if payload.get("update_step") is not None:
        return int(payload["update_step"])
    if allow_legacy_step and payload.get("step") is not None:
        return int(payload["step"])
    raise ValueError("checkpoint has no update_step; presentation counts are not optimizer updates")


def expected_manifest_position(metadata: dict[str, Any], update_step: int) -> int:
    """Return the fixed-manifest cursor implied by the active training phase.

    Global optimizer updates and manifest position diverge for historical S1
    continuation, which restarts the manifest at row zero. New checkpoints
    record both phase origins so exact resume can validate either recipe.
    """
    update_start = int(metadata.get("phase_update_start", 0))
    manifest_start = int(metadata.get("phase_manifest_start", 0))
    if update_step < update_start or manifest_start < 0:
        raise ValueError("invalid phase origins in checkpoint metadata")
    return manifest_start + update_step - update_start


def save_checkpoint(path: str | Path, *, adapter: torch.nn.Module,
                    update_step: int,
                    optimizer=None, scheduler=None, sampler=None,
                    config: dict | None = None, metadata: dict | None = None,
                    extra_modules: dict[str, torch.nn.Module] | None = None) -> str:
    """Atomically save adapter weights and the complete resumable run state."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "format_version": 2,
        "update_step": int(update_step),
        # Keep the historical key for readers that display checkpoint progress.
        "step": int(update_step),
        "step_semantics": "optimizer_updates",
        "adapter": adapter.state_dict(),
        "optimizer": optimizer.state_dict() if optimizer is not None else None,
        "scheduler": scheduler.state_dict() if scheduler is not None else None,
        "sampler": sampler.state_dict() if sampler is not None else None,
        "extra_modules": {
            name: module.state_dict() for name, module in (extra_modules or {}).items()
        },
        "rng": rng_state(),
        "config": config or {},
        "metadata": metadata or {},
    }
    handle, temp_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent,
    )
    os.close(handle)
    try:
        torch.save(payload, temp_name)
        with open(temp_name, "rb") as stream:
            os.fsync(stream.fileno())
        os.replace(temp_name, path)
    finally:
        if os.path.exists(temp_name):
            os.unlink(temp_name)
    return sha256_file(path)


def load_checkpoint(path: str | Path, *, adapter: torch.nn.Module,
                    mode: str = "weights_only", optimizer=None, scheduler=None,
                    sampler=None, expected_signature: dict[str, Any] | None = None,
                    manifest_sha256: str | None = None,
                    strict: bool = True, map_location="cpu",
                    extra_modules: dict[str, torch.nn.Module] | None = None) -> dict:
    """Load weights, or restore every component required for an exact resume.

    ``weights_only`` loads only model weights. ``exact_resume`` restores every
    run component, including the scheduler and data position. ``phase_continuation``
    restores optimizer, sampler, and RNG state but leaves the fresh scheduler
    supplied by the caller untouched. ``s1_continuation`` reproduces the
    historical S1 phase recipe: optimizer state is restored, while scheduler,
    sampler, and RNG are fresh and a fixed manifest starts at row zero.
    """
    modes = {"weights_only", "exact_resume", "phase_continuation", "s1_continuation"}
    if mode not in modes:
        raise ValueError(f"unknown checkpoint mode {mode!r}")
    payload = torch.load(path, map_location=map_location, weights_only=False)
    if not isinstance(payload, dict):
        raise ValueError("checkpoint must contain a mapping")
    state = payload.get("adapter", payload.get("state_dict", payload))
    adapter.load_state_dict(state, strict=strict)

    if mode == "exact_resume":
        required = {"update_step", "optimizer", "scheduler", "sampler", "rng", "metadata"}
        missing = {key for key in required if payload.get(key) is None}
        if missing:
            raise ValueError(f"exact resume requires checkpoint state: {sorted(missing)}")
        if optimizer is None or scheduler is None or sampler is None:
            raise ValueError("exact resume requires optimizer, scheduler, and sampler objects")
        if not isinstance(payload["sampler"], dict) or "manifest_position" not in payload["sampler"]:
            raise ValueError("exact resume requires a saved fixed-manifest position")
        if not isinstance(payload["rng"], dict):
            raise ValueError("exact resume requires complete RNG state")
        if not isinstance(payload["metadata"], dict):
            raise ValueError("exact resume requires checkpoint metadata")
        if int(payload["update_step"]) < 0:
            raise ValueError("checkpoint update_step must be nonnegative")
        if manifest_sha256 is None:
            raise ValueError("exact resume requires the current training manifest hash")
        saved_manifest = payload["metadata"].get("train_manifest_sha256")
        if saved_manifest != manifest_sha256:
            raise ValueError("training manifest hash differs from the exact-resume checkpoint")
        if expected_signature is None:
            raise ValueError("exact resume requires the current schedule signature")
        saved_signature = payload["metadata"].get("resume_signature")
        if saved_signature != expected_signature:
            raise ValueError("schedule or model configuration differs from the exact-resume checkpoint")

    if mode in {"phase_continuation", "s1_continuation"}:
        required = {"optimizer", "sampler", "rng"}
        missing = {key for key in required if payload.get(key) is None}
        if missing:
            raise ValueError(f"phase continuation requires checkpoint state: {sorted(missing)}")
        if optimizer is None:
            raise ValueError("phase continuation requires an optimizer object")
        if mode == "phase_continuation" and sampler is None:
            raise ValueError("phase continuation requires a sampler object")
        if not isinstance(payload["sampler"], dict) or not isinstance(payload["rng"], dict):
            raise ValueError("phase continuation requires valid sampler and RNG state")

    saved_modules = payload.get("extra_modules", {})
    if "projection" in payload:
        saved_modules = {**saved_modules, "projection": payload["projection"]}
    for name, module in (extra_modules or {}).items():
        saved_module = saved_modules.get(name)
        if saved_module is None:
            if mode in {"exact_resume", "phase_continuation", "s1_continuation"}:
                raise ValueError(f"exact resume checkpoint lacks {name} state")
            continue
        module.load_state_dict(saved_module, strict=strict)

    if mode == "exact_resume":
        optimizer.load_state_dict(payload["optimizer"])
        scheduler.load_state_dict(payload["scheduler"])
        sampler.load_state_dict(payload["sampler"])
        restore_rng_state(payload["rng"])
    elif mode == "phase_continuation":
        optimizer.load_state_dict(payload["optimizer"])
        sampler.load_state_dict(payload["sampler"])
        restore_rng_state(payload["rng"])
    elif mode == "s1_continuation":
        optimizer.load_state_dict(payload["optimizer"])
    return payload
```
