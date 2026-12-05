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
