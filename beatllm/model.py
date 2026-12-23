"""Selected Explore This → adapter → timestamp anchors → frozen Qwen model."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
from torch import Tensor, nn

from .adapters.multistream import FullResolutionRhythmAdapter
from .adapters.retrieval import ResidualCrossAttentionRetriever
from .backbones.qwen import QwenBackbone, generate as qwen_generate
from .encoders.base import MusicalFeatures
from .evaluation.controls import neutralize_features
from .representations.temporal import (
    AnchorConfig,
    chronological_latents_only,
    compose_question_embeddings,
    compose_question_first_embeddings,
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
                 anchor_embedding_mode: str = "native",
                 retriever: ResidualCrossAttentionRetriever | None = None,
                 question_conditioned: bool = True,
                 question_first: bool = False):
        super().__init__()
        self.adapter = adapter
        self.backbone = backbone
        self.anchor_config = anchor_config
        self.retriever = retriever
        self.question_conditioned = bool(question_conditioned)
        self.question_first = bool(question_first)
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

    def adapter_inputs(self, features: MusicalFeatures,
                       question_embeds: Tensor | None = None):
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
        beat_this_names = {"beat_this_hidden", "beat_this_logits"}
        if "beat_this_hidden" in features.streams:
            if self.retriever is not None:
                raise ValueError("Beat This! comparison does not use a question-conditioned retriever")
            if features.batch_size != 1:
                raise ValueError("explicit-anchor assembly currently processes one crop at a time")
            hidden_stream = features.streams["beat_this_hidden"]
            hidden_mask = (hidden_stream.valid[0] if hidden_stream.valid is not None else
                           torch.ones(hidden_stream.values.shape[1], dtype=torch.bool,
                                      device=hidden_stream.values.device))
            hidden = hidden_stream.values[:, hidden_mask].float()
            times = hidden_stream.times_s
            if times.ndim == 1:
                times = times[None]
            times = times[:, hidden_mask].float()
            logit_stream = features.streams.get("beat_this_logits")
            logits = None
            if logit_stream is not None:
                logit_mask = (logit_stream.valid[0] if logit_stream.valid is not None else
                              torch.ones(logit_stream.values.shape[1], dtype=torch.bool,
                                         device=logit_stream.values.device))
                logit_times = logit_stream.times_s
                if logit_times.ndim == 1:
                    logit_times = logit_times[None]
                if (logit_mask.shape != hidden_mask.shape or
                        not torch.equal(logit_mask, hidden_mask) or
                        not torch.allclose(logit_times[:, logit_mask].float(), times,
                                           atol=1e-6, rtol=0)):
                    raise ValueError("Beat This hidden/logit frames do not share exact coordinates")
                logits = logit_stream.values[:, logit_mask].float()
            if set(features.streams) - beat_this_names:
                raise ValueError("Beat This feature records may contain only hidden/logit streams")
            adapted = self.adapter(hidden, times, logits=logits)
            if adapted.ndim != 3 or adapted.shape[:2] != hidden.shape[:2]:
                raise ValueError("Beat This adapter must return aligned [B,T,H] latents")
            expected = round(features.duration_s * features.frame_rate_hz)
            if adapted.shape[1] != expected:
                raise ValueError(f"Beat This produced {adapted.shape[1]} frames; anchor config expects {expected}")
            empty = adapted.new_empty((0, adapted.shape[-1]))
            empty_times = times.new_empty((0,))
            return adapted[0], times[0], empty, empty_times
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
        post_context_fn = None
        if self.retriever is not None:
            if question_embeds is None:
                raise ValueError("retriever requires question_embeds")
            def post_context_fn(contextual: Tensor, valid: Tensor) -> Tensor:
                out, _ = self.retriever(contextual, valid, question_embeds)
                return out
        latents, _, _ = self.adapter(
            *values, *times, subgrid_mask=subgrid_mask, post_context_fn=post_context_fn,
        )
        frame_count = values[0].shape[1]
        frame_latents = latents[0, :frame_count]
        auxiliary_latents = latents[0, frame_count:]
        auxiliary_times = torch.cat((times[1][0], times[2][0]))
        return frame_latents, times[0][0], auxiliary_latents, auxiliary_times

    def _retriever_question_embeds(self, question: str, device: torch.device,
                                   *, retrieval_question: str | None = None,
                                   null_question_retrieval: bool = False) -> Tensor | None:
        if self.retriever is None:
            return None
        llm_dim = int(self.backbone.embedding_layer.weight.shape[1])
        if not self.question_conditioned or null_question_retrieval:
            return torch.zeros(1, 1, llm_dim, device=device,
                               dtype=self.backbone.embedding_layer.weight.dtype)
        q_text = question if retrieval_question is None else retrieval_question
        q_ids = self.backbone.tokenizer(q_text, add_special_tokens=False)["input_ids"]
        if not q_ids:
            return torch.zeros(1, 1, llm_dim, device=device,
                               dtype=self.backbone.embedding_layer.weight.dtype)
        q_tensor = torch.tensor(q_ids, dtype=torch.long, device=device).unsqueeze(0)
        with torch.no_grad():
            return self.backbone.embedding_layer(q_tensor)

    def build_input(self, features: MusicalFeatures, question: str, *,
                    enable_thinking: bool = False, condition: str = "actual",
                    donor_features: MusicalFeatures | None = None,
                    retrieval_question: str | None = None,
                    null_question_retrieval: bool = False) -> ModelInput:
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

        q_embeds = self._retriever_question_embeds(
            question, next(iter(features.streams.values())).values.device,
            retrieval_question=retrieval_question,
            null_question_retrieval=null_question_retrieval,
        )
        frame, frame_times, auxiliary, auxiliary_times = self.adapter_inputs(
            source, question_embeds=q_embeds,
        )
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
        if self.question_first:
            sentinel = "<<<BEATLLM_MUSICAL_SEQUENCE>>>"
            rendered = self.backbone.tokenizer.apply_chat_template(
                [{"role": "user", "content": f"{question}\n{sentinel}"}],
                tokenize=False, add_generation_prompt=True,
                enable_thinking=enable_thinking,
            )
            pre_text, post_text = rendered.split(sentinel)
            prefix_ids = torch.as_tensor(
                self.backbone.tokenizer(pre_text, add_special_tokens=False)["input_ids"],
                dtype=torch.long,
            )
            suffix_ids = torch.as_tensor(
                self.backbone.tokenizer(post_text, add_special_tokens=False)["input_ids"],
                dtype=torch.long,
            )
            combined = compose_question_first_embeddings(
                musical, prefix_ids, suffix_ids, self.backbone.embedding_layer,
            )
            q_token_count = int(prefix_ids.numel() + suffix_ids.numel())
        else:
            question_ids = self.backbone.chat_ids(
                [{"role": "user", "content": question}],
                enable_thinking=enable_thinking, add_generation_prompt=True,
            )
            combined = compose_question_embeddings(
                musical, question_ids, self.backbone.embedding_layer,
            )
            q_token_count = int(question_ids.numel())
        mask = torch.ones(combined.shape[:2], dtype=torch.long, device=combined.device)
        return ModelInput(combined, mask, musical.shape[1], q_token_count)

    def forward(self, features: MusicalFeatures, question: str,
                target_ids: Tensor | None = None, *, enable_thinking: bool = False,
                target_attention_mask: Tensor | None = None,
                condition: str = "actual",
                donor_features: MusicalFeatures | None = None,
                target_only_logits: bool = False,
                retrieval_question: str | None = None,
                null_question_retrieval: bool = False) -> dict[str, Any]:
        """Return prompt output or ordinary autoregressive cross-entropy."""
        prompt = self.build_input(
            features, question, enable_thinking=enable_thinking,
            condition=condition, donor_features=donor_features,
            retrieval_question=retrieval_question,
            null_question_retrieval=null_question_retrieval,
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
                 retrieval_question: str | None = None,
                 null_question_retrieval: bool = False,
                 **generation_kwargs) -> dict[str, Any]:
        prompt = self.build_input(
            features, question, enable_thinking=enable_thinking,
            condition=condition, donor_features=donor_features,
            retrieval_question=retrieval_question,
            null_question_retrieval=null_question_retrieval,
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
