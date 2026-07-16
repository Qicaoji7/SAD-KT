import torch

from sadkt.priors import PriorBank


def test_prior_bank_interpolates_age_and_handles_missing_metadata() -> None:
    maps = torch.zeros(2, 1, 2, 2)
    maps[1] = 1.0
    bank = PriorBank(maps, torch.tensor([5.0, 15.0]), ["wrist"])

    middle = bank.lookup(torch.tensor([10.0]), ["wrist"])
    missing = bank.lookup(torch.tensor([float("nan")]), [None])

    assert torch.allclose(middle, torch.full((1, 1, 2, 2), 0.5))
    assert torch.allclose(missing, torch.full((1, 1, 2, 2), 0.5))


def test_prior_bank_clamps_out_of_range_ages_and_supports_empty_batch() -> None:
    maps = torch.stack([torch.zeros(1, 2, 2), torch.ones(1, 2, 2)])
    bank = PriorBank(maps, torch.tensor([5.0, 15.0]), ["wrist"])
    outputs = bank.lookup(torch.tensor([-1.0, 99.0]), ["wrist", "wrist"])
    empty = bank.lookup(torch.empty(0), [])
    assert torch.allclose(outputs[0], torch.zeros(1, 2, 2))
    assert torch.allclose(outputs[1], torch.ones(1, 2, 2))
    assert empty.shape == (0, 1, 2, 2)
