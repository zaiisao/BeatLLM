"""Composition of frozen musical encoder, trainable adapter, and frozen Qwen."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
from torch import Tensor, nn

from .adapters.multistream import FullResolutionRhythmAdapter
from .backbones.qwen import QwenBackbone
from .encoders.base import MusicalFeatures
from .evaluation.controls import neutralize_features
from .representations.temporal import (AnchorConfig, chronological_latents_only,
                                       compose_question_embeddings, interleave_explicit_anchors)
from .representations.semantic import (NumericProbabilityProjection,
                                       SemanticTokenIds,
                                       semantic_slot_embeddings)


@dataclass
class ModelInput:
    inputs_embeds: Tensor
    attention_mask: Tensor
    musical_token_count: int
    question_token_count: int
    frame_latents: Tensor | None = None


class BeatLLM(nn.Module):
    """Current Explore This → V2 adapter → timestamp anchors → frozen Qwen."""

    def __init__(self, adapter: FullResolutionRhythmAdapter,
                 backbone: QwenBackbone, anchor_config: AnchorConfig = AnchorConfig(),
                 encoder: Any | None = None, semantic_mode: str = "none",
                 semantic_projection: NumericProbabilityProjection | None = None,
                 semantic_token_ids: SemanticTokenIds = SemanticTokenIds(),
                 temporal_mode: str = "explicit_anchor",
                 frame_classifier: nn.Module | None = None,
                 anchor_embedding_mode: str = "native"):
        super().__init__()
        self.adapter = adapter
        self.backbone = backbone
        self.encoder = encoder
        self.anchor_config = anchor_config
        if semantic_mode not in {"none", "neutral", "numeric", "mixture"}:
            raise ValueError(f"unsupported semantic mode {semantic_mode!r}")
        self.semantic_mode = semantic_mode
        self.semantic_projection = semantic_projection
        self.semantic_token_ids = semantic_token_ids
        if temporal_mode not in {"explicit_anchor", "chronological_latents"}:
            raise ValueError(f"unsupported temporal input mode {temporal_mode!r}")
        self.temporal_mode = temporal_mode
        if anchor_embedding_mode not in {"native", "constant_zero"}:
            raise ValueError(f"unsupported anchor embedding mode {anchor_embedding_mode!r}")
        self.anchor_embedding_mode = anchor_embedding_mode
        self.neutral_anchor_token_id = None
        if anchor_embedding_mode == "constant_zero":
            zero_ids = backbone.tokenizer("0", add_special_tokens=False)["input_ids"]
            if len(zero_ids) != 1:
                raise ValueError("the neutral timestamp placeholder must tokenize to one token")
            self.neutral_anchor_token_id = int(zero_ids[0])
        self.frame_classifier = frame_classifier
        self.backbone.freeze()
        if self.encoder is not None and hasattr(self.encoder, "model"):
            self.encoder.model.requires_grad_(False)
            self.encoder.model.eval()

    def adapter_inputs(self, features: MusicalFeatures):
        features.validate()
        forbidden = {"beat_times_seconds", "beat_times_s", "beat_values", "beat_positions",
                     "target_frames", "target_downbeat_frames", "ground_truth_events"}
        leaked = forbidden.intersection(features.metadata)
        for stream in features.streams.values():
            leaked.update(forbidden.intersection(stream.metadata))
        if leaked:
            raise ValueError(f"ground-truth event metadata must not be passed to the model: {sorted(leaked)}")
        required = ("transformer", "grid", "subgrid")
        if any(name not in features.streams for name in required):
            raise ValueError(f"Explore This adapter requires streams {required}")
        if features.batch_size != 1:
            raise ValueError("explicit-anchor assembly currently processes one crop at a time")
        streams = [features.streams[name] for name in required]
        values, times = [], []
        for stream in streams:
            mask = stream.valid[0] if stream.valid is not None else torch.ones(
                stream.values.shape[1], dtype=torch.bool, device=stream.values.device)
            if stream is streams[0]:
                frame_count = int(mask.sum())
                expected_duration = frame_count / features.frame_rate_hz
                if abs(features.duration_s - expected_duration) > 1e-5:
                    raise ValueError(
                        "crop duration must equal the valid native-frame extent "
                        f"({features.duration_s:g}s != {frame_count}/"
                        f"{features.frame_rate_hz:g}Hz)"
                    )
            val = stream.values[:, mask].float()
            t = stream.times_s if stream.times_s.ndim == 2 else stream.times_s[None]
            values.append(val)
            times.append(t[:, mask].float())
        subgrid_mask = torch.ones_like(times[2], dtype=torch.bool)
        latents, coordinates, valid = self.adapter(*values, *times, subgrid_mask=subgrid_mask)
        n_frame = values[0].shape[1]
        n_grid = values[1].shape[1]
        frame_latents = latents[0, :n_frame]
        auxiliary_latents = latents[0, n_frame:]
        auxiliary_times = torch.cat((times[1][0], times[2][0]), dim=0)
        posterior = values[2][0, :, :280]
        subgrid_times = times[2][0]
        return frame_latents, times[0][0], auxiliary_latents, auxiliary_times, posterior, subgrid_times

    def build_input(self, features: MusicalFeatures, question: str,
                    *, enable_thinking: bool = False,
                    condition: str = "actual",
                    donor_features: MusicalFeatures | None = None) -> ModelInput:
        source = features
        if condition == "donor":
            if donor_features is None:
                raise ValueError("donor condition requires donor_features")
            source = donor_features
        elif condition == "time_only_inputs":
            source = neutralize_features(features)
        elif condition not in {"actual", "time_only"}:
            raise ValueError(f"unknown musical-input condition {condition!r}")
        frame, frame_times, auxiliary, auxiliary_times, posterior, subgrid_times = self.adapter_inputs(source)
        if condition == "time_only":
            # Historical control zeros projected musical tokens after the
            # adapter, retaining native timestamp embeddings and layout.
            frame = torch.zeros_like(frame)
            auxiliary = torch.zeros_like(auxiliary)
        semantic = None
        semantic_times = None
        if self.semantic_mode != "none":
            semantic = semantic_slot_embeddings(self.semantic_mode, posterior,
                                                self.backbone.embedding_layer,
                                                self.semantic_projection,
                                                self.semantic_token_ids)
            if condition == "time_only":
                semantic = torch.zeros_like(semantic)
            semantic_times = subgrid_times
        if self.temporal_mode == "explicit_anchor":
            musical = interleave_explicit_anchors(
                frame, frame_times, auxiliary, auxiliary_times,
                self.backbone.tokenizer, self.backbone.embedding_layer, self.anchor_config,
                semantic, semantic_times,
                neutral_anchor_token_id=self.neutral_anchor_token_id)
        else:
            musical = chronological_latents_only(
                frame, frame_times, auxiliary, auxiliary_times, self.anchor_config,
                semantic, semantic_times)
        question_ids = self.backbone.chat_ids(
            [{"role": "user", "content": question}], enable_thinking=enable_thinking,
            add_generation_prompt=True)
        combined = compose_question_embeddings(musical, question_ids,
                                               self.backbone.embedding_layer)
        mask = torch.ones(combined.shape[:2], dtype=torch.long, device=combined.device)
        return ModelInput(combined, mask, musical.shape[1], question_ids.numel(), frame)

    def forward(self, features: MusicalFeatures, question: str,
                target_ids: Tensor | None = None, *, enable_thinking: bool = False,
                target_attention_mask: Tensor | None = None,
                condition: str = "actual",
                donor_features: MusicalFeatures | None = None,
                frame_targets: Tensor | None = None,
                frame_class_weights: Tensor | None = None,
                frame_loss_weight: float = 0.0) -> dict[str, Any]:
        """Training loss is over target tokens only, including supervised EOS."""
        prompt = self.build_input(features, question, enable_thinking=enable_thinking,
                                  condition=condition, donor_features=donor_features)
        if target_ids is None:
            output = self.backbone.model(inputs_embeds=prompt.inputs_embeds,
                                         attention_mask=prompt.attention_mask,
                                         return_dict=True)
            return {"outputs": output, "model_input": prompt}
        if target_ids.ndim == 1:
            target_ids = target_ids.unsqueeze(0)
        if target_ids.shape[0] != prompt.inputs_embeds.shape[0]:
            raise ValueError("target batch does not match prompt")
        target_embeds = self.backbone.embedding_layer(target_ids.to(prompt.inputs_embeds.device))
        sequence = torch.cat((prompt.inputs_embeds, target_embeds), dim=1)
        target_mask = (torch.ones_like(target_ids, dtype=prompt.attention_mask.dtype)
                       if target_attention_mask is None else target_attention_mask.to(prompt.attention_mask.dtype))
        attention = torch.cat((prompt.attention_mask, target_mask), dim=1)
        output = self.backbone.model(inputs_embeds=sequence, attention_mask=attention,
                                     return_dict=True)
        start = prompt.inputs_embeds.shape[1] - 1
        logits = output.logits[:, start:start + target_ids.shape[1], :]
        labels = target_ids.to(logits.device)
        if target_attention_mask is None:
            response_loss = torch.nn.functional.cross_entropy(
                logits.float().reshape(-1, logits.shape[-1]), labels.reshape(-1))
        else:
            response_loss = torch.nn.functional.cross_entropy(
                logits.float().reshape(-1, logits.shape[-1]), labels.reshape(-1),
                reduction="none")
            mask = target_attention_mask.to(response_loss.device).reshape(-1).float()
            response_loss = (response_loss * mask).sum() / mask.sum().clamp_min(1)

        frame_loss = None
        frame_logits = None
        if frame_targets is not None:
            if self.frame_classifier is None:
                raise ValueError("frame targets require a configured frame classifier")
            if prompt.frame_latents is None:
                raise RuntimeError("frame-aligned latents were not retained in the model input")
            frame_logits = self.frame_classifier(prompt.frame_latents.unsqueeze(0).float())
            targets = frame_targets.to(frame_logits.device, dtype=torch.long)
            if targets.ndim == 1:
                targets = targets.unsqueeze(0)
            if targets.shape != frame_logits.shape[:2]:
                raise ValueError("dense frame targets do not match the 50-Hz frame sequence")
            weights = (None if frame_class_weights is None else
                       frame_class_weights.to(frame_logits.device, dtype=torch.float32))
            frame_loss = torch.nn.functional.cross_entropy(
                frame_logits.reshape(-1, frame_logits.shape[-1]), targets.reshape(-1),
                weight=weights)
        if frame_loss is not None and frame_loss_weight < 0:
            raise ValueError("frame_loss_weight must be nonnegative")
        loss = response_loss + (frame_loss_weight * frame_loss if frame_loss is not None else 0.0)
        return {"loss": loss, "response_loss": response_loss, "frame_loss": frame_loss,
                "frame_logits": frame_logits, "logits": logits, "outputs": output,
                "model_input": prompt}

    def trainable_parameters(self):
        params = list(self.adapter.parameters())
        if self.semantic_projection is not None:
            params.extend(self.semantic_projection.parameters())
        if self.frame_classifier is not None:
            params.extend(self.frame_classifier.parameters())
        return params

    @torch.inference_mode()
    def generate(self, features: MusicalFeatures, question: str, *,
                 max_new_tokens: int = 256, enable_thinking: bool = False,
                 condition: str = "actual",
                 donor_features: MusicalFeatures | None = None,
                 **generation_kwargs) -> dict[str, Any]:
        prompt = self.build_input(features, question, enable_thinking=enable_thinking,
                                  condition=condition, donor_features=donor_features)
        generated = self.backbone.model.generate(
            inputs_embeds=prompt.inputs_embeds, attention_mask=prompt.attention_mask,
            max_new_tokens=max_new_tokens, eos_token_id=self.backbone.eos_token_id,
            pad_token_id=self.backbone.tokenizer.pad_token_id,
            do_sample=False, **generation_kwargs)
        ids = (generated[0, -max_new_tokens:].tolist() if generated.ndim == 2
               else generated[-max_new_tokens:].tolist())
        eos = self.backbone.eos_token_id in ids
        content = ids[:ids.index(self.backbone.eos_token_id)] if eos else ids
        return {"raw_token_ids": ids,
                "raw_text": self.backbone.tokenizer.decode(content, skip_special_tokens=False),
                "text": self.backbone.tokenizer.decode(content, skip_special_tokens=True).strip(),
                "eos": eos, "truncated": not eos and len(ids) >= max_new_tokens,
                "generated_tokens": len(content),
                "input_tokens": prompt.inputs_embeds.shape[1],
                "musical_tokens": prompt.musical_token_count,
                "question_tokens": prompt.question_token_count}
