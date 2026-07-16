import math

import torch

from sadkt.degradation import apply_synthetic_degradation, motion_blur_kernel


def test_motion_kernel_is_normalized() -> None:
    kernel = motion_blur_kernel(9, math.pi / 4, 3.0)
    assert kernel.shape == (9, 9)
    assert torch.allclose(kernel.sum(), torch.tensor(1.0))


def test_degradation_preserves_shape_and_rejects_tiny_images() -> None:
    image = torch.zeros(1, 1, 16, 16)
    degraded = apply_synthetic_degradation(
        image,
        kernel_size=13,
        angle_radians=0.0,
        intensity_sigma=2.0,
        gaussian_noise_std=0.01,
    )
    assert degraded.shape == image.shape
    try:
        apply_synthetic_degradation(
            torch.zeros(1, 1, 4, 4),
            kernel_size=13,
            angle_radians=0.0,
            intensity_sigma=2.0,
            gaussian_noise_std=0.01,
        )
    except ValueError:
        pass
    else:
        raise AssertionError("tiny image was accepted")
