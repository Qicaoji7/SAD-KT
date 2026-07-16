"""Conditional U-Net wrapper for structure-aware diffusion restoration."""

from __future__ import annotations

import torch
from torch import Tensor, nn

from .diffusion import DiffusionSchedule
from .losses import structure_aware_diffusion_loss


class StructureAwareDiffusion(nn.Module):
    """Conditional diffusion model with age and anatomical-site tokens."""

    def __init__(
        self,
        *,
        image_size: int = 512,
        num_sites: int = 1,
        cross_attention_dim: int = 128,
        block_out_channels: tuple[int, ...] = (64, 128, 256, 256),
    ) -> None:
        super().__init__()
        try:
            from diffusers import UNet2DConditionModel
        except ImportError as error:
            raise ImportError("Install sad-kt[diffusion] to build the diffusion model") from error

        if num_sites < 1:
            raise ValueError("num_sites must be positive")
        self.image_size = image_size
        self.num_sites = num_sites
        self.cross_attention_dim = cross_attention_dim
        self.age_encoder = nn.Sequential(
            nn.Linear(1, cross_attention_dim),
            nn.SiLU(),
            nn.Linear(cross_attention_dim, cross_attention_dim),
        )
        self.site_embedding = nn.Embedding(num_sites, cross_attention_dim)
        down_blocks = tuple(
            "CrossAttnDownBlock2D" if index >= 2 else "DownBlock2D"
            for index in range(len(block_out_channels))
        )
        up_blocks = tuple(
            "CrossAttnUpBlock2D" if index < 2 else "UpBlock2D"
            for index in range(len(block_out_channels))
        )
        self.unet = UNet2DConditionModel(
            sample_size=image_size,
            in_channels=2,
            out_channels=1,
            layers_per_block=2,
            block_out_channels=block_out_channels,
            down_block_types=down_blocks,
            up_block_types=up_blocks,
            cross_attention_dim=cross_attention_dim,
            attention_head_dim=8,
            norm_num_groups=32,
        )

    def condition_tokens(self, ages: Tensor, site_ids: Tensor) -> Tensor:
        if ages.ndim != 1 or site_ids.ndim != 1 or ages.shape != site_ids.shape:
            raise ValueError("ages and site_ids must be matching one-dimensional tensors")
        if torch.any((site_ids < 0) | (site_ids >= self.num_sites)):
            raise ValueError("site_id lies outside the configured vocabulary")
        age_token = self.age_encoder((ages / 18.0).unsqueeze(-1)).unsqueeze(1)
        site_token = self.site_embedding(site_ids).unsqueeze(1)
        return torch.cat([age_token, site_token], dim=1)

    def forward(
        self,
        x_t: Tensor,
        timesteps: Tensor,
        degraded: Tensor,
        ages: Tensor,
        site_ids: Tensor,
    ) -> Tensor:
        if x_t.shape != degraded.shape:
            raise ValueError("x_t and degraded condition must have matching shapes")
        tokens = self.condition_tokens(ages, site_ids)
        return self.unet(
            torch.cat([x_t, degraded], dim=1),
            timesteps,
            encoder_hidden_states=tokens,
        ).sample

    def training_loss(
        self,
        clean: Tensor,
        degraded: Tensor,
        ages: Tensor,
        site_ids: Tensor,
        schedule: DiffusionSchedule,
        *,
        lambda_edge: float = 0.1,
    ) -> dict[str, Tensor]:
        timesteps = torch.randint(
            0,
            schedule.num_train_steps,
            (clean.shape[0],),
            device=clean.device,
        )
        noise = torch.randn_like(clean)
        x_t = schedule.add_noise(clean, noise, timesteps)
        predicted_noise = self(x_t, timesteps, degraded, ages, site_ids)
        return structure_aware_diffusion_loss(
            predicted_noise,
            noise,
            x_t,
            clean,
            schedule.alpha_bar(timesteps),
            lambda_edge=lambda_edge,
        )

    @torch.no_grad()
    def restore(
        self,
        degraded: Tensor,
        ages: Tensor,
        site_ids: Tensor,
        schedule: DiffusionSchedule,
        *,
        num_steps: int = 4,
    ) -> Tensor:
        """Run the four-step deterministic sampler from the degraded image."""
        x_t = degraded.clone()
        timesteps = schedule.inference_timesteps(num_steps)
        for index, timestep in enumerate(timesteps):
            previous = timesteps[index + 1] if index + 1 < len(timesteps) else -1
            batch_timestep = torch.full(
                (degraded.shape[0],),
                int(timestep.item()),
                dtype=torch.long,
                device=degraded.device,
            )
            predicted_noise = self(x_t, batch_timestep, degraded, ages, site_ids)
            x_t, _ = schedule.ddim_step(x_t, predicted_noise, timestep, previous)
        return x_t
