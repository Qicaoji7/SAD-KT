"""Structure-aware diffusion losses from Eqs. (2)-(4)."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor


def sobel_gradients(image: Tensor) -> Tensor:
    """Return concatenated horizontal and vertical Sobel responses."""
    if image.ndim != 4:
        raise ValueError("image must have shape [batch, channels, height, width]")
    kernel_x = image.new_tensor(
        [[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]]
    ) / 8.0
    kernel_y = kernel_x.transpose(0, 1)
    channels = image.shape[1]
    kernels = torch.stack([kernel_x, kernel_y]).unsqueeze(1)
    kernels = kernels.repeat(channels, 1, 1, 1)
    padded = F.pad(image, (1, 1, 1, 1), mode="replicate")
    gradients = F.conv2d(padded, kernels, groups=channels)
    return gradients.reshape(image.shape[0], channels * 2, *image.shape[-2:])


def reconstruct_x0(
    x_t: Tensor,
    predicted_noise: Tensor,
    alpha_bar_t: Tensor,
) -> Tensor:
    """Reconstruct the clean image estimate from Eq. (3)."""
    while alpha_bar_t.ndim < x_t.ndim:
        alpha_bar_t = alpha_bar_t.unsqueeze(-1)
    return (
        x_t - torch.sqrt(1.0 - alpha_bar_t) * predicted_noise
    ) / torch.sqrt(alpha_bar_t)


def structure_aware_diffusion_loss(
    predicted_noise: Tensor,
    target_noise: Tensor,
    x_t: Tensor,
    x0: Tensor,
    alpha_bar_t: Tensor,
    lambda_edge: float = 0.1,
) -> dict[str, Tensor]:
    """Compute the noise MSE plus the Sobel-domain L1 regularizer."""
    if predicted_noise.shape != target_noise.shape or x_t.shape != x0.shape:
        raise ValueError("diffusion tensors must use matching shapes")
    if predicted_noise.shape != x_t.shape:
        raise ValueError("predicted noise and image tensors must match")

    simple = F.mse_loss(predicted_noise, target_noise)
    x0_hat = reconstruct_x0(x_t, predicted_noise, alpha_bar_t)
    edge = F.l1_loss(sobel_gradients(x0_hat), sobel_gradients(x0))
    total = simple + lambda_edge * edge
    return {"loss": total, "loss_simple": simple, "loss_edge": edge, "x0_hat": x0_hat}
