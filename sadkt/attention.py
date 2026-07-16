"""Epiphysis-aware attention primitives.

The dense function implements Eq. (5) from the paper exactly. The sampling
helper is shared by the Deformable DETR adapter, where the same negative prior
bias is evaluated only at the sparse sampling locations.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import Tensor


def epiphysis_aware_attention(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    epiphysis_prior: Tensor,
    gamma: Tensor | float = 1.0,
) -> tuple[Tensor, Tensor]:
    """Apply scaled dot-product attention with a negative spatial prior.

    Args:
        query: Tensor shaped ``[batch, heads, queries, dim]``.
        key: Tensor shaped ``[batch, heads, keys, dim]``.
        value: Tensor shaped ``[batch, heads, keys, value_dim]``.
        epiphysis_prior: Per-key probabilities shaped ``[batch, keys]`` or
            ``[batch, 1, 1, keys]``.
        gamma: Non-negative strength of the soft-suppression bias.

    Returns:
        The attended values and normalized attention weights.
    """
    if query.ndim != 4 or key.ndim != 4 or value.ndim != 4:
        raise ValueError("query, key, and value must be four-dimensional")
    if key.shape[:-1] != value.shape[:-1]:
        raise ValueError("key and value must share batch, head, and token axes")
    if query.shape[:2] != key.shape[:2] or query.shape[-1] != key.shape[-1]:
        raise ValueError("query and key dimensions are incompatible")

    if epiphysis_prior.ndim == 2:
        epiphysis_prior = epiphysis_prior[:, None, None, :]
    if epiphysis_prior.ndim != 4 or epiphysis_prior.shape[-1] != key.shape[-2]:
        raise ValueError("epiphysis_prior must provide one probability per key")

    logits = torch.matmul(query, key.transpose(-2, -1)) / math.sqrt(query.shape[-1])
    gamma_tensor = torch.as_tensor(gamma, dtype=logits.dtype, device=logits.device)
    if gamma_tensor.numel() != 1:
        raise ValueError("gamma must be a scalar")
    if gamma_tensor.detach().item() < 0:
        raise ValueError("gamma must be non-negative")
    weights = torch.softmax(logits - gamma_tensor * epiphysis_prior, dim=-1)
    return torch.matmul(weights, value), weights


def sample_prior_at_locations(prior: Tensor, locations: Tensor) -> Tensor:
    """Bilinearly sample a canonical prior at normalized ``(x, y)`` points.

    Args:
        prior: Tensor shaped ``[batch, 1, height, width]`` with values in
            ``[0, 1]``.
        locations: Tensor shaped ``[batch, ..., 2]`` in normalized ``[0, 1]``
            coordinates.

    Returns:
        Sampled probabilities with shape ``locations.shape[:-1]``.
    """
    if prior.ndim != 4 or prior.shape[1] != 1:
        raise ValueError("prior must have shape [batch, 1, height, width]")
    if locations.ndim < 3 or locations.shape[0] != prior.shape[0]:
        raise ValueError("locations must share the prior batch axis")
    if locations.shape[-1] != 2:
        raise ValueError("locations must end in normalized (x, y) coordinates")

    batch = locations.shape[0]
    output_shape = locations.shape[:-1]
    grid = locations.reshape(batch, -1, 1, 2).mul(2).sub(1)
    sampled = F.grid_sample(
        prior,
        grid,
        mode="bilinear",
        padding_mode="zeros",
        align_corners=False,
    )
    return sampled[:, 0, :, 0].reshape(output_shape)
