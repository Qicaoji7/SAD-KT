"""Dependency-light smoke test for the paper-specific primitives."""

from __future__ import annotations

import torch

from sadkt.attention import epiphysis_aware_attention
from sadkt.diffusion import DiffusionSchedule
from sadkt.losses import structure_aware_diffusion_loss
from sadkt.priors import PriorBank


def main() -> None:
    query = key = torch.ones(1, 1, 2, 4)
    value = torch.arange(8, dtype=torch.float32).view(1, 1, 2, 4)
    prior = torch.tensor([[0.0, 1.0]])
    attended, weights = epiphysis_aware_attention(query, key, value, prior)

    schedule = DiffusionSchedule()
    clean = torch.randn(1, 1, 16, 16)
    noise = torch.randn_like(clean)
    timestep = torch.tensor([42])
    noisy = schedule.add_noise(clean, noise, timestep)
    losses = structure_aware_diffusion_loss(
        noise,
        noise,
        noisy,
        clean,
        schedule.alpha_bar(timestep),
    )

    bank = PriorBank(
        torch.stack([torch.zeros(1, 8, 8), torch.ones(1, 8, 8)]),
        torch.tensor([5.0, 15.0]),
        ["wrist"],
    )
    looked_up = bank.lookup(torch.tensor([10.0]), ["wrist"])
    assert attended.shape == (1, 1, 2, 4)
    assert weights[..., 1].mean() < weights[..., 0].mean()
    assert losses["loss"].item() < 1e-8
    assert torch.allclose(looked_up.mean(), torch.tensor(0.5))
    print("SAD-KT smoke test passed")


if __name__ == "__main__":
    main()
