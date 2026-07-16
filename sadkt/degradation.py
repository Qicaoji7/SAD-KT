"""Physics-grounded synthetic degradation used for stress testing."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import Tensor


def motion_blur_kernel(
    size: int,
    angle_radians: float,
    intensity_sigma: float,
    *,
    dtype: torch.dtype = torch.float32,
    device: torch.device | str | None = None,
) -> Tensor:
    """Create a normalized, Gaussian-tapered line-spread kernel.

    The manuscript specifies kernel size, orientation, and an intensity
    parameter called sigma but not the line-spread parameterization. This
    implementation uses sigma as the longitudinal Gaussian scale.
    """
    if size not in {5, 9, 13}:
        raise ValueError("size must be one of 5, 9, or 13 pixels")
    if not 1.0 <= intensity_sigma <= 5.0:
        raise ValueError("intensity_sigma must lie in [1, 5]")

    coordinates = torch.arange(size, dtype=dtype, device=device) - (size - 1) / 2
    yy, xx = torch.meshgrid(coordinates, coordinates, indexing="ij")
    cosine = math.cos(angle_radians)
    sine = math.sin(angle_radians)
    along = xx * cosine + yy * sine
    across = -xx * sine + yy * cosine
    line_width = 0.45
    kernel = torch.exp(-0.5 * (along / intensity_sigma) ** 2)
    kernel = kernel * torch.exp(-0.5 * (across / line_width) ** 2)
    return kernel / kernel.sum().clamp_min(torch.finfo(dtype).eps)


def apply_synthetic_degradation(
    image: Tensor,
    *,
    kernel_size: int,
    angle_radians: float,
    intensity_sigma: float,
    gaussian_noise_std: float,
    generator: torch.Generator | None = None,
) -> Tensor:
    """Apply motion blur followed by additive Gaussian noise."""
    if image.ndim != 4:
        raise ValueError("image must have shape [batch, channels, height, width]")
    if not 0.005 <= gaussian_noise_std <= 0.02:
        raise ValueError("gaussian_noise_std must lie in [0.005, 0.02]")
    kernel = motion_blur_kernel(
        kernel_size,
        angle_radians,
        intensity_sigma,
        dtype=image.dtype,
        device=image.device,
    )
    channels = image.shape[1]
    padding = kernel_size // 2
    if image.shape[-2] <= padding or image.shape[-1] <= padding:
        raise ValueError("image height and width must exceed half the kernel size")
    weight = kernel.expand(channels, 1, kernel_size, kernel_size)
    blurred = F.conv2d(
        F.pad(
            image,
            (padding,) * 4,
            mode="reflect",
        ),
        weight,
        groups=channels,
    )
    noise = torch.randn(
        blurred.shape,
        dtype=blurred.dtype,
        device=blurred.device,
        generator=generator,
    )
    return blurred + gaussian_noise_std * noise
