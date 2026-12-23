"""Train only the adapter using frozen encoders and language models."""
import argparse
import json
from pathlib import Path
import random

import numpy as np
import torch
from torch.utils.data import DataLoader
from transformers import get_cosine_schedule_with_warmup

from beatllm.config import load_config
from beatllm.data import MusicQA, read_manifest
from beatllm.model import load_model


def train(config):
    settings = config["training"]
    seed = settings["seed"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    data = config["data"]
    train_rows = read_manifest(data["train_manifest"])
    val_rows = read_manifest(data["dev_manifest"])
    train_ids, val_ids = ({r["recording_id"] for r in rows} for rows in (train_rows, val_rows))
    if train_ids & val_ids:
        raise ValueError("Training and validation recordings overlap")
    # Exclude benchmark recordings during model development.
    excluded = set(data.get("sealed_corpora", ["gtzan"]))
    if any(r.split("/")[0].lower() in excluded for r in train_ids | val_ids):
        raise ValueError("A sealed corpus appears in training or validation")

    training = MusicQA(data["root"], config["encoder"]["name"], data["train_manifest"])
    validation = MusicQA(data["root"], config["encoder"]["name"], data["dev_manifest"])
    if not len(training) or not len(validation):
        raise ValueError("Empty training or validation dataset")
    loader = DataLoader(training, batch_size=None, shuffle=True,
                        generator=torch.Generator().manual_seed(seed))
    out = Path(settings["output_dir"])
    out.mkdir(parents=True, exist_ok=False)
    (out / "config.json").write_text(json.dumps(config, indent=2))
    model = load_model(config)
    optimizer = torch.optim.AdamW(model.adapter.parameters(), lr=settings["learning_rate"],
                                  weight_decay=settings.get("weight_decay", 0.01))
    steps = settings["steps"]
    accumulate = settings.get("gradient_accumulation", 1)
    scheduler = get_cosine_schedule_with_warmup(optimizer, settings["warmup_steps"], steps)
    iterator = iter(loader)
    model.train()

    for step in range(1, steps + 1):
        optimizer.zero_grad(set_to_none=True)
        losses = []
        for _ in range(accumulate):
            try:
                row = next(iterator)
            except StopIteration:
                iterator = iter(loader)
                row = next(iterator)
            loss = model(model.encode(row["spect"]), row["question"], row["answer"])
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite response loss")
            (loss / accumulate).backward()
            losses.append(float(loss.detach()))
        grad = torch.nn.utils.clip_grad_norm_(model.adapter.parameters(),
                                              settings.get("gradient_clip", 1.),
                                              error_if_nonfinite=True)
        optimizer.step()
        scheduler.step()
        print(json.dumps(dict(step=step, loss=float(np.mean(losses)), grad_norm=float(grad))), flush=True)
        if step % settings["save_every"] == 0 or step == steps:
            model.eval()
            with torch.no_grad():
                values = [float(model(model.encode(r["spect"]), r["question"], r["answer"]))
                          for r in validation]
            checkpoint = out / f"step-{step:06d}.pt"
            torch.save({"adapter": model.adapter.state_dict(), "step": step,
                        "validation_loss": float(np.mean(values)), "config": config}, checkpoint)
            print(json.dumps(dict(step=step, validation_loss=float(np.mean(values)),
                                  checkpoint=str(checkpoint))), flush=True)
            model.train()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("config")
    train(load_config(parser.parse_args().config))
