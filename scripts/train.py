"""Train only the adapter using frozen encoders and language models."""
import argparse
import json
from pathlib import Path
from statistics import mean

import torch
from torch.utils.data import DataLoader
from transformers import get_cosine_schedule_with_warmup, set_seed

from beatllm.config import load_config
from beatllm.data import MusicQA
from beatllm.model import load_model


def train(config):
    data = config["data"]
    settings = config["training"]
    seed = settings["seed"]
    set_seed(seed)

    training = MusicQA(data["root"], data["train_manifest"])
    validation = MusicQA(data["root"], data["dev_manifest"])
    train_ids = {row["recording_id"] for row in training.rows}
    val_ids = {row["recording_id"] for row in validation.rows}
    if train_ids & val_ids:
        raise ValueError("Training and validation recordings overlap")
    if not len(training) or not len(validation):
        raise ValueError("Empty training or validation dataset")

    loader_generator = torch.Generator()
    loader_generator.manual_seed(seed)
    loader = DataLoader(
        training,
        batch_size=None,
        shuffle=True,
        generator=loader_generator,
    )
    output_dir = Path(settings["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=False)
    config_path = output_dir / "config.json"
    config_json = json.dumps(config, indent=2)
    config_path.write_text(config_json)

    model = load_model(config)
    optimizer = torch.optim.AdamW(
        model.adapter.parameters(),
        lr=settings["learning_rate"],
        weight_decay=settings["weight_decay"],
    )
    steps = settings["steps"]
    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=settings["warmup_steps"],
        num_training_steps=steps,
    )
    iterator = iter(loader)
    model.train()

    for step in range(1, steps + 1):
        optimizer.zero_grad(set_to_none=True)
        try:
            training_row = next(iterator)
        except StopIteration:
            iterator = iter(loader)
            training_row = next(iterator)

        features = model.encode(training_row["spect"])
        loss = model(features, training_row["question"], training_row["answer"])
        if not torch.isfinite(loss):
            raise FloatingPointError("Non-finite response loss")
        loss.backward()

        grad_norm = torch.nn.utils.clip_grad_norm_(
            model.adapter.parameters(),
            settings["gradient_clip"],
            error_if_nonfinite=True,
        )
        optimizer.step()
        scheduler.step()

        training_log = {
            "step": step,
            "loss": float(loss.detach()),
            "grad_norm": float(grad_norm),
        }
        print(json.dumps(training_log), flush=True)

        if step % settings["save_every"] == 0 or step == steps:
            model.eval()
            validation_losses = []
            with torch.no_grad():
                for validation_row in validation:
                    features = model.encode(validation_row["spect"])
                    validation_loss = model(
                        features, validation_row["question"], validation_row["answer"]
                    )
                    validation_losses.append(float(validation_loss))

            validation_loss = mean(validation_losses)
            checkpoint_path = output_dir / f"step-{step:06d}.pt"
            checkpoint = {
                "adapter": model.adapter.state_dict(),
                "step": step,
                "validation_loss": validation_loss,
                "config": config,
            }
            torch.save(checkpoint, checkpoint_path)

            validation_log = {
                "step": step,
                "validation_loss": validation_loss,
                "checkpoint": str(checkpoint_path),
            }
            print(json.dumps(validation_log), flush=True)
            model.train()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("config")
    args = parser.parse_args()
    config = load_config(args.config)
    train(config)
