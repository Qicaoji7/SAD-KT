import torch

from sadkt.diffusion import DiffusionSchedule


def test_reported_schedule_and_four_step_sampler() -> None:
    schedule = DiffusionSchedule()
    assert schedule.num_train_steps == 1000
    assert torch.allclose(schedule.betas[[0, -1]], torch.tensor([1e-4, 2e-2]))
    assert schedule.inference_timesteps(4).tolist() == [999, 666, 333, 0]


def test_ddim_final_step_returns_x0_estimate() -> None:
    schedule = DiffusionSchedule(num_train_steps=10)
    x_t = torch.randn(1, 1, 4, 4)
    noise = torch.randn_like(x_t)
    previous, x0_hat = schedule.ddim_step(x_t, noise, 3, -1)
    assert torch.allclose(previous, x0_hat)
