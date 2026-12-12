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

