import torch

from sadkt.losses import sobel_gradients, structure_aware_diffusion_loss


def test_sobel_loss_penalizes_shifted_edge() -> None:
    clean = torch.zeros(1, 1, 8, 8)
    clean[:, :, :, 4:] = 1.0
    shifted = torch.zeros_like(clean)
    shifted[:, :, :, 5:] = 1.0

    aligned = torch.nn.functional.l1_loss(sobel_gradients(clean), sobel_gradients(clean))
    misaligned = torch.nn.functional.l1_loss(sobel_gradients(shifted), sobel_gradients(clean))
    assert aligned.item() == 0.0
    assert misaligned.item() > 0.0


def test_perfect_noise_prediction_reconstructs_x0() -> None:
    x0 = torch.randn(2, 1, 8, 8)
    noise = torch.randn_like(x0)
    alpha_bar = torch.tensor([0.8, 0.6])
    view = alpha_bar[:, None, None, None]
    x_t = view.sqrt() * x0 + (1 - view).sqrt() * noise
    losses = structure_aware_diffusion_loss(noise, noise, x_t, x0, alpha_bar)
    assert losses["loss_simple"].item() == 0.0
    assert torch.allclose(losses["x0_hat"], x0, atol=1e-5)


def test_sobel_channels_do_not_mix() -> None:
    image = torch.zeros(1, 2, 8, 8)
    image[:, 0, :, 4:] = 1.0
    gradients = sobel_gradients(image).view(1, 2, 2, 8, 8)
    assert gradients[:, 0].abs().sum() > 0
    assert gradients[:, 1].abs().sum() == 0
