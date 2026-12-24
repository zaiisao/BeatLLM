"""Continuous audio features, native timestamp tokens, and response-only CE."""
import torch
from transformers import AutoModelForCausalLM, AutoModelForMultimodalLM, AutoTokenizer
from torch import nn
from torch.nn import functional as F

from .adapter import RhythmAdapter
from .encoders import FPS, load_encoder


def load_llm(name, revision=None, device="cuda:0", loader="causal"):
    tokenizer = AutoTokenizer.from_pretrained(name, revision=revision)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    if loader == "causal":
        model_class = AutoModelForCausalLM
    elif loader == "multimodal":
        model_class = AutoModelForMultimodalLM
    else:
        raise ValueError(f"Unknown language model loader: {loader}")

    model = model_class.from_pretrained(name, revision=revision, device_map=device)
    model.requires_grad_(False).eval()
    return model, tokenizer


class BeatLLM(nn.Module):
    def __init__(self, encoder, adapter, llm, tokenizer, template_kwargs=None,
                 target_only_logits=False):
        super().__init__()

        self.encoder = encoder.requires_grad_(False).eval()
        self.adapter = adapter
        self.llm = llm.requires_grad_(False).eval()
        self.tokenizer = tokenizer
        self.template_kwargs = template_kwargs or {}
        self.target_only_logits = target_only_logits

    def train(self, mode=True):
        super().train(mode)
        self.encoder.eval()
        self.llm.eval()
        return self

    @property
    def device(self):
        return self.llm.get_input_embeddings().weight.device

    @property
    def embeddings(self):
        return self.llm.get_input_embeddings()

    def question_ids(self, question):
        ids = self.tokenizer.apply_chat_template(
            [{"role": "user", "content": question}], tokenize=True,
            add_generation_prompt=True, **self.template_kwargs)
        return torch.as_tensor(getattr(ids, "input_ids", ids), dtype=torch.long).flatten()

    def reset_positions(self):
        # Qwen multimodal rotary offsets persist between calls.
        for module in self.llm.modules():
            if "rope_deltas" in vars(module):
                module.rope_deltas = None

    def encode(self, spect):
        spect = spect.to(self.device, dtype=torch.float32)
        return self.encoder(spect)

    def music_embeddings(self, streams):
        return self.music_embeddings_from_adapter(self.adapter(streams))

    def music_embeddings_from_adapter(self, adapter_outputs, start=0., end=None):
        frame, frame_times, aux, aux_times = adapter_outputs
        if end is not None:
            frame_keep = (frame_times >= start - 1e-6) & (frame_times < end - 1e-6)
            aux_keep = (aux_times >= start - 1e-6) & (aux_times < end - 1e-6)
            frame = frame[frame_keep]
            frame_times = (frame_times[frame_keep] - start).clamp_min(0)
            aux = aux[aux_keep]
            aux_times = (aux_times[aux_keep] - start).clamp_min(0)

        n = len(frame)
        expected_times = torch.arange(n, device=frame.device) / FPS
        assert torch.allclose(frame_times, expected_times, atol=1e-5, rtol=0)

        frame_times = torch.arange(n, dtype=torch.float64, device=self.device) / FPS

        timestamp_text = [f"{time:.2f}:" for time in frame_times.tolist()]
        tokenized_timestamps = self.tokenizer(timestamp_text, add_special_tokens=False)

        timestamp_groups = tokenized_timestamps["input_ids"]
        timestamp_ids = torch.tensor(
            [token_id for group in timestamp_groups for token_id in group],
            dtype=torch.long, device=self.device
        )

        timestamp_embeddings = self.embeddings(
            timestamp_ids
        )
        timestamp_times = frame_times.repeat_interleave(
            torch.tensor([len(group) for group in timestamp_groups], device=self.device)
        )

        duration = n / FPS
        keep = (aux_times >= -1e-6) & (aux_times < duration - 1e-9)
        embeddings = torch.cat((timestamp_embeddings, frame, aux[keep]))
        times = torch.cat((timestamp_times, frame_times, aux_times[keep].double()))
        return embeddings[times.argsort(stable=True)][None]

    def prompt(self, streams, question):
        music = self.music_embeddings(streams)
        return self.prompt_from_music(music, question)

    def prompt_from_music(self, music, question):
        question_ids = self.question_ids(question).to(self.device)
        text = self.embeddings(question_ids)[None]
        return torch.cat((music.to(text.dtype), text), dim=1)

    def forward(self, streams, question, answer):
        """One example; accumulation in train.py controls effective batch size."""
        prompt = self.prompt(streams, question)
        answer_ids = self.tokenizer(answer, add_special_tokens=False)["input_ids"]
        target_ids = torch.tensor(
            answer_ids + [self.tokenizer.eos_token_id],
            dtype=torch.long,
            device=self.device,
        )[None]

        inputs = torch.cat((prompt, self.embeddings(target_ids)), dim=1)
        target_start = prompt.shape[1] - 1
        target_end = target_start + target_ids.shape[1]

        attention_mask = torch.ones(inputs.shape[:2], dtype=torch.long, device=self.device)

        model_args = {
            "inputs_embeds": inputs,
            "attention_mask": attention_mask,
            "use_cache": False,
            "return_dict": True,
        }

        if self.target_only_logits:
            logits_device = self.llm.get_output_embeddings().weight.device
            model_args["logits_to_keep"] = torch.arange(
                target_start, target_end, device=logits_device
            )

        self.reset_positions()
        logits = self.llm(**model_args).logits
        if not self.target_only_logits:
            logits = logits[:, target_start:target_end]

        return F.cross_entropy(
            logits.float().flatten(0, 1), target_ids.flatten().to(logits.device)
        )

    @torch.no_grad()
    def generate(self, prompts, max_new_tokens=512):
        """Batch independent questions using left padding."""
        n = max(p.shape[1] for p in prompts)

        padded = prompts[0].new_zeros((len(prompts), n, prompts[0].shape[-1]))
        mask = torch.zeros((len(prompts), n), dtype=torch.long, device=self.device)

        for i, prompt in enumerate(prompts):
            padded[i, -prompt.shape[1]:] = prompt[0]
            mask[i, -prompt.shape[1]:] = 1

        tok = self.tokenizer
        self.reset_positions()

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
    llm_config = config["llm"]
    llm, tokenizer = load_llm(
        name=llm_config["name"],
        revision=llm_config.get("revision"),
        loader=llm_config.get("loader", "causal"),
        device=device,
    )

    # Normalize each selected Transformer representation independently.
    adapter = RhythmAdapter(
        dimensions=encoder.dimensions,
        llm_dim=llm.get_input_embeddings().weight.shape[-1],
        transformer_chunks=len(encoder.transformer_layers),
        **config.get("adapter", {}),
    ).to(device)

    # Assemble the frozen base model and trainable adapter.
    model = BeatLLM(
        encoder=encoder,
        adapter=adapter,
        llm=llm,
        tokenizer=tokenizer,
        template_kwargs=llm_config.get("template_kwargs"),
        target_only_logits=llm_config.get("target_only_logits", False),
    )

    if config.get("adapter_checkpoint"):
        # Checkpoints store the adapter state dict under the "adapter" key.
        checkpoint = torch.load(
            config["adapter_checkpoint"], map_location="cpu", weights_only=False
        )
        # Loading on CPU keeps checkpoint deserialization independent of model placement.
        adapter_state_dict = checkpoint["adapter"]
        model.adapter.load_state_dict(adapter_state_dict, strict=True)

    return model.eval()
