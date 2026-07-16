import torch

from sadkt.attention import epiphysis_aware_attention, sample_prior_at_locations


def test_high_prior_suppresses_attention_weight() -> None:
    query = torch.ones(1, 1, 1, 2)
    key = torch.ones(1, 1, 2, 2)
    value = torch.tensor([[[[1.0], [10.0]]]])
    prior = torch.tensor([[0.0, 1.0]])

    _, baseline = epiphysis_aware_attention(query, key, value, prior, gamma=0.0)
    output, suppressed = epiphysis_aware_attention(query, key, value, prior, gamma=2.0)

    assert suppressed[..., 1].item() < baseline[..., 1].item()
    assert output.item() < 5.5


def test_prior_sampling_uses_normalized_xy_coordinates() -> None:
    prior = torch.tensor([[[[0.0, 1.0], [0.0, 1.0]]]])
    locations = torch.tensor([[[0.25, 0.5], [0.75, 0.5]]])
    sampled = sample_prior_at_locations(prior, locations)
    assert torch.allclose(sampled, torch.tensor([[0.0, 1.0]]), atol=1e-6)


def test_prior_sampling_zeros_out_locations_beyond_image() -> None:
    prior = torch.ones(1, 1, 2, 2)
    locations = torch.tensor([[[2.0, 2.0]]])
    sampled = sample_prior_at_locations(prior, locations)
    assert sampled.item() == 0.0


def test_gamma_must_be_non_negative_scalar() -> None:
    query = key = value = torch.ones(1, 1, 1, 2)
    prior = torch.zeros(1, 1)
    for gamma in (-1.0, torch.tensor([1.0, 2.0])):
        try:
            epiphysis_aware_attention(query, key, value, prior, gamma)
        except ValueError:
            pass
        else:
            raise AssertionError("invalid gamma was accepted")
