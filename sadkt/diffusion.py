"""Linear DDPM schedule and deterministic four-step DDIM updates."""

from __future__ import annotations

import torch
from torch import Tensor, nn


class DiffusionSchedule(nn.Module):
    """The 1,000-step linear beta schedule reported in the paper."""

    def __init__(
        self,
        num_train_steps: int = 1_000,
        beta_start: float = 1e-4,
        beta_end: float = 2e-2,
    ) -> None:
        super().__init__()
        if num_train_steps < 2:
            raise ValueError("num_train_steps must be at least two")
        betas = torch.linspace(beta_start, beta_end, num_train_steps)
        alphas = 1.0 - betas
        self.register_buffer("betas", betas)
        self.register_buffer("alpha_bars", torch.cumprod(alphas, dim=0))

    @property
    def num_train_steps(self) -> int:
        return self.betas.numel()

    def alpha_bar(self, timesteps: Tensor) -> Tensor:
        return self.alpha_bars[timesteps]

    def add_noise(self, x0: Tensor, noise: Tensor, timesteps: Tensor) -> Tensor:
        alpha_bar = self.alpha_bar(timesteps)
        while alpha_bar.ndim < x0.ndim:
            alpha_bar = alpha_bar.unsqueeze(-1)
        return torch.sqrt(alpha_bar) * x0 + torch.sqrt(1.0 - alpha_bar) * noise

    def inference_timesteps(self, num_steps: int = 4) -> Tensor:
        if not 1 < num_steps <= self.num_train_steps:
            raise ValueError("num_steps must be between two and num_train_steps")
        return torch.linspace(
            self.num_train_steps - 1,
            0,
            num_steps,
            dtype=torch.float64,
            device=self.alpha_bars.device,
        ).round().long()

    def ddim_step(
        self,
        x_t: Tensor,
        predicted_noise: Tensor,
        timestep: int | Tensor,
        previous_timestep: int | Tensor,
    ) -> tuple[Tensor, Tensor]:
        """Apply a deterministic DDIM update with ``eta=0``."""
        timestep = int(torch.as_tensor(timestep).item())
        previous_timestep = int(torch.as_tensor(previous_timestep).item())
        alpha_t = self.alpha_bars[timestep].to(x_t)
        alpha_previous = (
            self.alpha_bars[previous_timestep].to(x_t)
            if previous_timestep >= 0
            else x_t.new_tensor(1.0)
        )
        x0_hat = (
            x_t - torch.sqrt(1.0 - alpha_t) * predicted_noise
        ) / torch.sqrt(alpha_t)
        x_previous = (
            torch.sqrt(alpha_previous) * x0_hat
            + torch.sqrt(1.0 - alpha_previous) * predicted_noise
        )
        return x_previous, x0_hat
