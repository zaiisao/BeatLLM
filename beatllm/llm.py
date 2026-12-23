"""Load frozen Hugging Face language models without duplicating their code."""
from dataclasses import dataclass

import torch


@dataclass
class LanguageModel:
    model: torch.nn.Module
    tokenizer: object
    template_kwargs: dict
    target_only_logits: bool

    @property
    def embeddings(self):
        return self.model.get_input_embeddings()

    def question_ids(self, question):
        ids = self.tokenizer.apply_chat_template(
            [{"role": "user", "content": question}], tokenize=True,
            add_generation_prompt=True, **self.template_kwargs)
        return torch.as_tensor(getattr(ids, "input_ids", ids), dtype=torch.long).flatten()

    def answer_ids(self, answer):
        ids = self.tokenizer(answer, add_special_tokens=False)["input_ids"]
        return torch.tensor([*ids, self.tokenizer.eos_token_id], dtype=torch.long)

    def reset_positions(self):
        # Qwen multimodal rotary offsets are stateful across generation calls.
        for module in self.model.modules():
            if "rope_deltas" in vars(module):
                module.rope_deltas = None


def load_llm(name, revision=None, device="cuda:0", dtype="bfloat16",
             loader="causal", template_kwargs=None, target_only_logits=False,
             local_files_only=True):
    from transformers import AutoModelForCausalLM, AutoModelForMultimodalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(name, revision=revision, local_files_only=local_files_only)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model_class = {"causal": AutoModelForCausalLM, "multimodal": AutoModelForMultimodalLM}[loader]
    model = model_class.from_pretrained(name, revision=revision, dtype=getattr(torch, dtype),
                                        device_map=device, local_files_only=local_files_only)
    model.requires_grad_(False).eval()
    return LanguageModel(model, tokenizer, template_kwargs or {}, target_only_logits)
