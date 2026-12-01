"""Adapt frozen Explore This features to frozen Qwen."""
from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.nn.functional import cross_entropy

from .adapters.multistream import FullResolutionRhythmAdapter
from .backbones.qwen import QwenBackbone, generate, load_qwen
from .encoders.base import MusicalFeatures
from .representations.semantic import NumericProbabilityProjection, semantic_slot_embeddings
from .representations.temporal import AnchorConfig, compose_question_embeddings, interleave_explicit_anchors


@dataclass
class ModelInput:
    inputs_embeds: Tensor
    attention_mask: Tensor
    musical_token_count: int
    question_token_count: int


class BeatLLM(nn.Module):
    """The adapter and optional semantic projection are the trainable modules."""

    def __init__(self, adapter: FullResolutionRhythmAdapter,
                 backbone: QwenBackbone, anchor_config: AnchorConfig = AnchorConfig(),
                 semantic_mode: str = "none",
                 semantic_projection: NumericProbabilityProjection | None = None):
        super().__init__()
        self.adapter = adapter
        self.backbone = backbone
        self.anchor_config = anchor_config
        self.semantic_mode = semantic_mode
        self.semantic_projection = semantic_projection

        if semantic_mode not in {"none", "neutral", "numeric", "mixture"}:
            raise ValueError(f"unsupported semantic mode {semantic_mode!r}")
        self.backbone.freeze()

    def musical_embeddings(self, features: MusicalFeatures,
                           time_only: bool = False) -> Tensor:
        # Cache loaders and the encoder validate tensor shapes, bounds and finiteness.
        # Keep the leakage guard here because callers may construct features directly.
        forbidden = {"beat_times_seconds", "beat_times_s", "beat_values", "beat_positions",
                     "target_frames", "target_downbeat_frames", "ground_truth_events"}
        leaked = forbidden.intersection(features.metadata)
        for stream in features.streams.values():
            leaked.update(forbidden.intersection(stream.metadata))
        if leaked:
            raise ValueError(f"ground-truth event metadata must not be passed to the model: {sorted(leaked)}")
        if features.batch_size != 1:
            raise ValueError("explicit-anchor assembly currently processes one crop at a time")

        values, times = [], []
        for name in ("transformer", "grid", "subgrid"):
            stream = features.streams[name]
            mask = stream.valid[0] if stream.valid is not None else slice(None)
            values.append(stream.values[:, mask].float())
            times.append(stream.times_s.reshape(1, -1)[:, mask].float())

        latents, _, _ = self.adapter(*values, *times)
        n_frames = values[0].shape[1]
        frame, auxiliary = latents[0, :n_frames], latents[0, n_frames:]
        frame_times, grid_times, subgrid_times = (t[0] for t in times)
        auxiliary_times = torch.cat((grid_times, subgrid_times))

        # Historical control: remove projected content, not timestamp anchors.
        if time_only:
            frame = torch.zeros_like(frame)
            auxiliary = torch.zeros_like(auxiliary)

        semantic = semantic_times = None
        if self.semantic_mode != "none":
            posterior = values[2][0, :, :280]
            semantic = semantic_slot_embeddings(
                self.semantic_mode, posterior, self.backbone.embedding_layer,
                self.semantic_projection,
            )
            if time_only:
                semantic = torch.zeros_like(semantic)
            semantic_times = subgrid_times

        return interleave_explicit_anchors(
            frame, frame_times, auxiliary, auxiliary_times,
            self.backbone.tokenizer, self.backbone.embedding_layer, self.anchor_config,
            semantic, semantic_times,
        )

    def build_input(self, features: MusicalFeatures, question: str,
                    *, enable_thinking: bool = False, condition: str = "actual",
                    donor_features: MusicalFeatures | None = None) -> ModelInput:
        if condition == "donor":
            if donor_features is None:
                raise ValueError("donor condition requires donor_features")
            features = donor_features
        elif condition not in {"actual", "time_only"}:
            raise ValueError(f"unknown musical-input condition {condition!r}")

        musical = self.musical_embeddings(features, time_only=condition == "time_only")
        question_ids = self.backbone.chat_ids(
            [{"role": "user", "content": question}], enable_thinking=enable_thinking,
            add_generation_prompt=True,
        )
        combined = compose_question_embeddings(musical, question_ids, self.backbone.embedding_layer)
        attention = torch.ones(combined.shape[:2], dtype=torch.long, device=combined.device)
        return ModelInput(combined, attention, musical.shape[1], question_ids.numel())

    def forward(self, features: MusicalFeatures, question: str, target_ids: Tensor,
                *, enable_thinking: bool = False, target_attention_mask: Tensor | None = None,
                condition: str = "actual", donor_features: MusicalFeatures | None = None,
                return_logits: bool = False) -> Tensor | tuple[Tensor, Tensor]:
        """Causal cross-entropy over the response, including EOS."""
        prompt = self.build_input(
            features, question, enable_thinking=enable_thinking,
            condition=condition, donor_features=donor_features,
        )
        if target_ids.ndim == 1:
            target_ids = target_ids.unsqueeze(0)
        if target_ids.shape[0] != prompt.inputs_embeds.shape[0]:
            raise ValueError("target batch does not match prompt")

        target_embeddings = self.backbone.embedding_layer(target_ids.to(prompt.inputs_embeds.device))
        sequence = torch.cat((prompt.inputs_embeds, target_embeddings), dim=1)
        target_mask = (torch.ones_like(target_ids, dtype=prompt.attention_mask.dtype)
                       if target_attention_mask is None else target_attention_mask.to(prompt.attention_mask.dtype))
        attention = torch.cat((prompt.attention_mask, target_mask), dim=1)
        output = self.backbone.model(inputs_embeds=sequence, attention_mask=attention, return_dict=True)

        start = prompt.inputs_embeds.shape[1] - 1
        logits = output.logits[:, start:start + target_ids.shape[1]]
        scores = logits.float().reshape(-1, logits.shape[-1])
        labels = target_ids.to(logits.device).reshape(-1)
        if target_attention_mask is None:
            loss = cross_entropy(scores, labels)
        else:
            token_losses = cross_entropy(scores, labels, reduction="none")
            mask = target_attention_mask.to(token_losses.device).reshape(-1).float()
            loss = (token_losses * mask).sum() / mask.sum().clamp_min(1)

        return (loss, logits) if return_logits else loss

    def trainable_parameters(self):
        parameters = list(self.adapter.parameters())
        if self.semantic_projection is not None:
            parameters.extend(self.semantic_projection.parameters())
        return parameters

    @torch.inference_mode()
    def generate(self, features: MusicalFeatures, question: str, *,
                 max_new_tokens: int = 256, enable_thinking: bool = False,
                 condition: str = "actual", donor_features: MusicalFeatures | None = None,
                 **generation_kwargs) -> dict:
        prompt = self.build_input(
            features, question, enable_thinking=enable_thinking,
            condition=condition, donor_features=donor_features,
        )
        result = generate(
            self.backbone, prompt.inputs_embeds, prompt.attention_mask,
            max_new_tokens=max_new_tokens, **generation_kwargs,
        )
        result.update(
            input_tokens=prompt.inputs_embeds.shape[1],
            musical_tokens=prompt.musical_token_count,
            question_tokens=prompt.question_token_count,
        )
        return result


def build_model(config: dict) -> BeatLLM:
    """Construct the same model for training, evaluation, and inference."""
    model_config = config["model"]
    backbone = load_qwen(
        model_config["backbone"], model_config.get("backbone_revision"),
        model_config.get("dtype", "bfloat16"),
        model_config.get("device_map", "auto"),
        local_files_only=bool(model_config.get("local_files_only", False)),
    )
    device = backbone.embedding_layer.weight.device
    hidden_size = int(backbone.model.config.text_config.hidden_size)

    adapter = FullResolutionRhythmAdapter(
        llm_dim=hidden_size, **config.get("adapter", {}),
    ).to(device)

    representation = config.get("representation", {})
    anchors = AnchorConfig(
        frame_rate_hz=float(representation.get("frame_rate_hz", 50)),
        duration_s=float(representation.get("excerpt_seconds", 5)),
        decimals=int(representation.get("timestamp_decimals", 2)),
        coordinate_version=representation.get("coordinate_version", "v2_crop_relative"),
    )

    semantic_mode = representation.get("semantic", "none")
    projection = None
    if semantic_mode == "numeric":
        projection = NumericProbabilityProjection(
            hidden_size, device=device, dtype=torch.float32,
        )

    return BeatLLM(
        adapter, backbone, anchors,
        semantic_mode=semantic_mode, semantic_projection=projection,
    )
