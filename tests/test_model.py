import pytest
import torch

pytest.importorskip("diffusers")

from sadkt.diffusion import DiffusionSchedule
from sadkt.model import StructureAwareDiffusion


def test_tiny_conditional_diffusion_forward_and_loss() -> None:
    model = StructureAwareDiffusion(
        image_size=32,
        num_sites=2,
        cross_attention_dim=32,
        block_out_channels=(32, 32, 64, 64),
    )
    schedule = DiffusionSchedule(num_train_steps=20)
    clean = torch.randn(1, 1, 32, 32)
    degraded = torch.randn_like(clean)
    losses = model.training_loss(
        clean,
        degraded,
        torch.tensor([8.0]),
        torch.tensor([1]),
        schedule,
    )
    assert losses["loss"].ndim == 0
    assert torch.isfinite(losses["loss"])
