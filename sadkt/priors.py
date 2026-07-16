"""Age- and site-conditioned epiphyseal probability maps."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np
import torch
from torch import Tensor, nn


class PriorBank(nn.Module):
    """A non-parametric repository ``P(age, site)`` of canonical priors."""

    def __init__(
        self,
        maps: Tensor,
        age_anchors: Tensor,
        sites: Sequence[str],
        counts: Tensor | None = None,
    ) -> None:
        super().__init__()
        if maps.ndim != 4:
            raise ValueError("maps must have shape [ages, sites, height, width]")
        if age_anchors.ndim != 1 or len(age_anchors) < 2:
            raise ValueError("age_anchors must contain at least two values")
        if not torch.isfinite(age_anchors).all():
            raise ValueError("age_anchors must be finite")
        if not sites:
            raise ValueError("at least one anatomical site is required")
        if maps.shape[:2] != (len(age_anchors), len(sites)):
            raise ValueError("map axes do not match age anchors and sites")
        if len(set(sites)) != len(sites):
            raise ValueError("site names must be unique")
        if not torch.all(age_anchors[1:] > age_anchors[:-1]):
            raise ValueError("age anchors must be strictly increasing")
        if counts is None:
            counts = torch.ones(maps.shape[:2], dtype=maps.dtype, device=maps.device)
        if counts.shape != maps.shape[:2]:
            raise ValueError("counts must have shape [ages, sites]")

        self.register_buffer("maps", maps.float().clamp(0, 1))
        self.register_buffer("age_anchors", age_anchors.float())
        self.register_buffer("counts", counts.float().clamp_min(0))
        self.sites = tuple(str(site) for site in sites)
        self.site_to_index = {site: index for index, site in enumerate(self.sites)}

    @classmethod
    def load(cls, path: str | Path) -> "PriorBank":
        payload = np.load(path, allow_pickle=False)
        return cls(
            maps=torch.from_numpy(payload["maps"]),
            age_anchors=torch.from_numpy(payload["age_anchors"]),
            sites=[str(site) for site in payload["sites"].tolist()],
            counts=torch.from_numpy(payload["counts"]) if "counts" in payload else None,
        )

    def save(self, path: str | Path) -> None:
        np.savez_compressed(
            path,
            maps=self.maps.detach().cpu().numpy(),
            age_anchors=self.age_anchors.detach().cpu().numpy(),
            sites=np.asarray(self.sites),
            counts=self.counts.detach().cpu().numpy(),
        )

    def marginal_mean(self) -> Tensor:
        weights = self.counts / self.counts.sum().clamp_min(1.0)
        return (self.maps * weights[..., None, None]).sum(dim=(0, 1))

    def lookup(self, ages: Tensor, sites: Sequence[str | None]) -> Tensor:
        """Return priors shaped ``[batch, 1, height, width]``.

        Missing age uses the training-count-weighted marginal prior, matching
        the missing-metadata condition in the paper. Unknown sites use the
        site-marginal prior for the requested age.
        """
        if ages.ndim != 1 or len(ages) != len(sites):
            raise ValueError("ages and sites must define the same one-dimensional batch")
        if len(ages) == 0:
            return self.maps.new_empty((0, 1, *self.maps.shape[-2:]))
        results = []
        marginal = self.marginal_mean()
        for age, site in zip(ages.to(self.maps.device), sites):
            if torch.isnan(age):
                results.append(marginal)
                continue

            upper = int(torch.searchsorted(self.age_anchors, age).item())
            upper = min(max(upper, 1), len(self.age_anchors) - 1)
            lower = upper - 1
            denominator = (self.age_anchors[upper] - self.age_anchors[lower]).clamp_min(1e-6)
            fraction = ((age - self.age_anchors[lower]) / denominator).clamp(0, 1)

            if site in self.site_to_index:
                site_index = self.site_to_index[str(site)]
                lower_map = self.maps[lower, site_index]
                upper_map = self.maps[upper, site_index]
            else:
                lower_weights = self.counts[lower]
                upper_weights = self.counts[upper]
                lower_map = (
                    self.maps[lower] * lower_weights[:, None, None]
                ).sum(0) / lower_weights.sum().clamp_min(1.0)
                upper_map = (
                    self.maps[upper] * upper_weights[:, None, None]
                ).sum(0) / upper_weights.sum().clamp_min(1.0)
            results.append(torch.lerp(lower_map, upper_map, fraction))
        return torch.stack(results).unsqueeze(1)
