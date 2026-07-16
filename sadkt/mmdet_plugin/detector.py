"""Deformable DETR with age-conditioned epiphyseal prior bias.

The detector layer construction follows OpenMMLab MMDetection 3.1.0,
licensed under Apache-2.0.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Dict, Tuple

import torch
import torch.nn.functional as F
from mmdet.models.detectors import DeformableDETR
from mmdet.models.layers import (
    DeformableDetrTransformerDecoder,
    SinePositionalEncoding,
)
from mmdet.registry import MODELS
from torch import Tensor, nn

from sadkt.priors import PriorBank

from .layers import EpiphysisAwareEncoder


def inverse_softplus(value: float) -> float:
    if value <= 0:
        raise ValueError("gamma_init must be positive")
    return math.log(math.expm1(value))


@MODELS.register_module()
class EpiphysisAwareDeformableDETR(DeformableDETR):
    """MMDetection 3.1 implementation of the knowledge-guided detector."""

    def __init__(
        self,
        *args,
        prior_path: str,
        gamma_init: float = 1.0,
        **kwargs,
    ) -> None:
        super().__init__(*args, **kwargs)
        self.prior_bank = PriorBank.load(Path(prior_path))
        self.raw_gamma = nn.Parameter(torch.tensor(inverse_softplus(gamma_init)))

    @property
    def gamma(self) -> Tensor:
        return F.softplus(self.raw_gamma)

    def _init_layers(self) -> None:
        self.positional_encoding = SinePositionalEncoding(**self.positional_encoding)
        self.encoder = EpiphysisAwareEncoder(**self.encoder)
        self.decoder = DeformableDetrTransformerDecoder(**self.decoder)
        self.embed_dims = self.encoder.embed_dims
        if not self.as_two_stage:
            self.query_embedding = nn.Embedding(self.num_queries, self.embed_dims * 2)
        num_feats = self.positional_encoding.num_feats
        if num_feats * 2 != self.embed_dims:
            raise ValueError("positional encoding dimensions do not match the encoder")
        self.level_embed = nn.Parameter(
            torch.empty(self.num_feature_levels, self.embed_dims)
        )
        if self.as_two_stage:
            self.memory_trans_fc = nn.Linear(self.embed_dims, self.embed_dims)
            self.memory_trans_norm = nn.LayerNorm(self.embed_dims)
            self.pos_trans_fc = nn.Linear(self.embed_dims * 2, self.embed_dims * 2)
            self.pos_trans_norm = nn.LayerNorm(self.embed_dims * 2)
        else:
            self.reference_points_fc = nn.Linear(self.embed_dims, 2)

    def pre_transformer(
        self,
        mlvl_feats: Tuple[Tensor],
        batch_data_samples=None,
    ) -> Tuple[Dict, Dict]:
        encoder_inputs, decoder_inputs = super().pre_transformer(
            mlvl_feats,
            batch_data_samples,
        )
        if batch_data_samples is None:
            raise ValueError("batch_data_samples are required for age-conditioned priors")
        feature = encoder_inputs["feat"]
        ages = torch.tensor(
            [
                self._coerce_age(sample.metainfo.get("age_years"))
                for sample in batch_data_samples
            ],
            dtype=self.prior_bank.maps.dtype,
            device=self.prior_bank.maps.device,
        )
        sites = [
            self._coerce_site(sample.metainfo.get("site"))
            for sample in batch_data_samples
        ]
        prior = self.prior_bank.lookup(ages, sites).to(
            device=feature.device,
            dtype=torch.float32,
        )
        encoder_inputs["epiphysis_prior"] = self._apply_metadata_flips(
            prior, batch_data_samples
        )
        return encoder_inputs, decoder_inputs

    def forward_encoder(
        self,
        feat: Tensor,
        feat_mask: Tensor,
        feat_pos: Tensor,
        spatial_shapes: Tensor,
        level_start_index: Tensor,
        valid_ratios: Tensor,
        epiphysis_prior: Tensor,
    ) -> Dict:
        memory = self.encoder(
            query=feat,
            query_pos=feat_pos,
            key_padding_mask=feat_mask,
            spatial_shapes=spatial_shapes,
            level_start_index=level_start_index,
            valid_ratios=valid_ratios,
            epiphysis_prior=epiphysis_prior,
            gamma=self.gamma,
        )
        return {
            "memory": memory,
            "memory_mask": feat_mask,
            "spatial_shapes": spatial_shapes,
        }

    @staticmethod
    def _apply_metadata_flips(prior: Tensor, batch_data_samples) -> Tensor:
        transformed = []
        for sample_prior, sample in zip(prior, batch_data_samples):
            metadata = sample.metainfo
            if not metadata.get("flip", False):
                transformed.append(sample_prior)
                continue

            direction = metadata.get("flip_direction")
            if direction == "horizontal":
                transformed.append(sample_prior.flip(-1))
            elif direction == "vertical":
                transformed.append(sample_prior.flip(-2))
            elif direction == "diagonal":
                transformed.append(sample_prior.flip((-2, -1)))
            else:
                raise ValueError(f"unsupported flip_direction: {direction!r}")
        return torch.stack(transformed)

    @staticmethod
    def _coerce_age(value) -> float:
        if value is None:
            return math.nan
        try:
            return float(value)
        except (TypeError, ValueError) as error:
            raise ValueError(f"age_years must be numeric, got {value!r}") from error

    @staticmethod
    def _coerce_site(value) -> str | None:
        if value is None or value == "":
            return None
        return str(value)
