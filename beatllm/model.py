"""Continuous audio features, native timestamp tokens, and response-only CE."""
from functools import lru_cache

import torch
from torch import nn
from torch.nn import functional as F

from .adapter import RhythmAdapter
from .encoders import FPS, load_encoder
from .llm import load_llm


class BeatLLM(nn.Module):
    def __init__(self, encoder, adapter, language):
        super().__init__()
        self.encoder = encoder.requires_grad_(False).eval()
        self.adapter = adapter
        self.language = language
        self.llm = language.model.requires_grad_(False).eval()

    def train(self, mode=True):
        super().train(mode)
        self.encoder.eval()
        self.llm.eval()
        return self

    @property
    def device(self):
        return self.language.embeddings.weight.device

    def encode(self, spect):
        return self.encoder(spect.to(self.device, dtype=torch.float32))

    @lru_cache(maxsize=32768)
    def timestamp_ids(self, frame):
        return self.language.tokenizer(f"{frame / FPS:.2f}:", add_special_tokens=False)["input_ids"]

    def music_embeddings(self, streams):
        frame, frame_times, aux, aux_times = self.adapter(streams)
        n = len(frame)
        if not n or not torch.allclose(frame_times, torch.arange(n, device=frame.device) / FPS,
                                       atol=1e-5, rtol=0):
            raise ValueError("Expected contiguous crop-relative 50 Hz frames")

        # Stable time order, retaining V2 float64 anchor and float32 auxiliary times.
        groups = [self.timestamp_ids(i) for i in range(n)]
        ids = torch.tensor([t for group in groups for t in group], device=self.device)
        anchors = self.language.embeddings(ids)
        times = torch.tensor([i / FPS for i in range(n)], dtype=torch.float64, device=self.device)
        anchor_times = times.repeat_interleave(torch.tensor([len(g) for g in groups], device=self.device))
        keep = (aux_times >= -1e-6) & (aux_times < n / FPS - 1e-9)
        coordinates = torch.cat((anchor_times, times, aux_times[keep].double()))
        content = torch.cat((anchors, frame, aux[keep]))
        return content[torch.argsort(coordinates, stable=True)][None]

    def prompt(self, streams, question):
        music = self.music_embeddings(streams)
        question_ids = self.language.question_ids(question).to(self.device)
        text = self.language.embeddings(question_ids)[None]
        return torch.cat((music.to(text.dtype), text), dim=1)

    def forward(self, streams, question, answer):
        """One example; accumulation in train.py controls effective batch size."""
        prompt = self.prompt(streams, question)
        target = self.language.answer_ids(answer).to(self.device)[None]
        inputs = torch.cat((prompt, self.language.embeddings(target)), dim=1)
        start = prompt.shape[1] - 1
        mask = torch.ones(inputs.shape[:2], device=self.device, dtype=torch.long)
        kwargs = {}
        if self.language.target_only_logits:
            out_device = self.llm.get_output_embeddings().weight.device
            kwargs["logits_to_keep"] = torch.arange(start, start + target.shape[1], device=out_device)
        self.language.reset_positions()
        logits = self.llm(inputs_embeds=inputs, attention_mask=mask,
                          use_cache=False, return_dict=True, **kwargs).logits
        if not self.language.target_only_logits:
            logits = logits[:, start:start + target.shape[1]]
        return F.cross_entropy(logits.float().flatten(0, 1), target.flatten().to(logits.device))

    @torch.no_grad()
    def generate(self, prompts, max_new_tokens=512):
        """Batch independent questions using left padding."""
        n = max(p.shape[1] for p in prompts)
        padded = prompts[0].new_zeros((len(prompts), n, prompts[0].shape[-1]))
        mask = torch.zeros((len(prompts), n), dtype=torch.long, device=self.device)
        for i, prompt in enumerate(prompts):
            padded[i, -prompt.shape[1]:] = prompt[0]
            mask[i, -prompt.shape[1]:] = 1
        tok = self.language.tokenizer
        self.language.reset_positions()
        outputs = self.llm.generate(inputs_embeds=padded, attention_mask=mask,
                                    max_new_tokens=max_new_tokens, do_sample=False,
                                    eos_token_id=tok.eos_token_id, pad_token_id=tok.pad_token_id)
        results = []
        for ids in outputs[:, -max_new_tokens:].tolist():
            terminated = tok.eos_token_id in ids
            content = ids[:ids.index(tok.eos_token_id)] if terminated else ids
            results.append({"token_ids": content, "raw_token_ids": ids,
                            "text": tok.decode(content, skip_special_tokens=True).strip(),
                            "eos": terminated})
        return results


def load_model(config):
    device = config.get("device", "cuda:0")

    # Load the frozen feature encoder and language model on the requested device.
    encoder = load_encoder(**config["encoder"], device=device)
    llm = load_llm(**config["llm"], device=device)

    # The adapter maps encoder features into the LLM embedding space.
    adapter_input_dimensions = encoder.dimensions
    adapter_output_dimension = llm.embeddings.weight.shape[-1]
    adapter_device = llm.embeddings.weight.device
    if config["encoder"]["name"] == "explore_this":
        transformer_chunks = 4
    else:
        transformer_chunks = 1

    adapter = RhythmAdapter(
        input_dimensions=adapter_input_dimensions,
        output_dimension=adapter_output_dimension,
        transformer_chunks=transformer_chunks,
        **config.get("adapter", {}),
    ).to(adapter_device)

    # Assemble the frozen base model and trainable adapter.
    model = BeatLLM(encoder=encoder, adapter=adapter, language=llm)

    if config.get("adapter_checkpoint"):
        # Checkpoints store the adapter state dict under the "adapter" key.
        checkpoint = torch.load(
            config["adapter_checkpoint"], map_location="cpu", weights_only=False
        )
        # Loading on CPU keeps checkpoint deserialization independent of model placement.
        adapter_state_dict = checkpoint["adapter"]
        model.adapter.load_state_dict(adapter_state_dict, strict=True)
    return model.eval()
