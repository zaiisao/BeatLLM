from __future__ import annotations

import torch

from musicllm.training.checkpoint import checkpoint_step, load_checkpoint, save_checkpoint


class TinySampler:
    def __init__(self):
        self.count = 0

    def state_dict(self):
        return {"count": self.count}

    def load_state_dict(self, state):
        self.count = state["count"]


def test_atomic_checkpoint_restores_weights_optimizer_sampler_and_rng(tmp_path):
    torch.manual_seed(12)
    model = torch.nn.Linear(3, 2)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    sampler = TinySampler()
    sampler.count = 7
    expected = {k: v.clone() for k, v in model.state_dict().items()}
    path = tmp_path / "step.pt"
    save_checkpoint(path, adapter=model, step=3, optimizer=optimizer,
                    sampler=sampler, config={"seed": 12})
    with torch.no_grad():
        for p in model.parameters():
            p.add_(5)
    sampler.count = 0
    payload = load_checkpoint(path, adapter=model, optimizer=optimizer,
                              sampler=sampler, restore_rng=False)
    assert payload["step"] == 3
    assert sampler.count == 7
    assert all(torch.equal(model.state_dict()[k], v) for k, v in expected.items())


def test_checkpoint_step_supports_historical_update_keys():
    assert checkpoint_step({"step": 12}) == 12
    assert checkpoint_step({"updates": 20}) == 20
    assert checkpoint_step({"updates": 20, "cumulative_updates": 120}) == 120
    assert checkpoint_step({}) == 0

