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
