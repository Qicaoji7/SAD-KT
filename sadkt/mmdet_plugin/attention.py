"""Epiphysis-aware multi-scale deformable attention for MMCV 2.0.

The forward structure is adapted from OpenMMLab MMCV 2.0.0, licensed under
Apache-2.0, with the sampled epiphyseal bias added before softmax.
"""

from __future__ import annotations

from typing import Optional

import torch
from mmcv.ops import MultiScaleDeformableAttention
from mmcv.ops.multi_scale_deform_attn import (
    MultiScaleDeformableAttnFunction,
    multi_scale_deformable_attn_pytorch,
)
from mmcv.utils import IS_CUDA_AVAILABLE, IS_MLU_AVAILABLE
from torch import Tensor

from sadkt.attention import sample_prior_at_locations


class EpiphysisAwareMultiScaleDeformableAttention(MultiScaleDeformableAttention):
    """Apply ``-gamma * M_epi`` to sparse sampling-point logits."""

    def forward(
        self,
        query: Tensor,
        key: Optional[Tensor] = None,
        value: Optional[Tensor] = None,
        identity: Optional[Tensor] = None,
        query_pos: Optional[Tensor] = None,
        key_padding_mask: Optional[Tensor] = None,
        reference_points: Optional[Tensor] = None,
        spatial_shapes: Optional[Tensor] = None,
        level_start_index: Optional[Tensor] = None,
        epiphysis_prior: Optional[Tensor] = None,
        gamma: Tensor | float = 1.0,
        valid_ratios: Optional[Tensor] = None,
        **kwargs,
    ) -> Tensor:
        del key, kwargs
        if value is None:
            value = query
        if identity is None:
            identity = query
        if query_pos is not None:
            query = query + query_pos
        if not self.batch_first:
            query = query.permute(1, 0, 2)
            value = value.permute(1, 0, 2)

        batch, num_query, _ = query.shape
        _, num_value, _ = value.shape
        if (
            spatial_shapes is None
            or reference_points is None
            or level_start_index is None
        ):
            raise ValueError("deformable attention requires spatial metadata")
        if int((spatial_shapes[:, 0] * spatial_shapes[:, 1]).sum()) != num_value:
            raise ValueError("spatial_shapes do not match the value sequence")

        value = self.value_proj(value)
        if key_padding_mask is not None:
            value = value.masked_fill(key_padding_mask[..., None], 0.0)
        value = value.view(batch, num_value, self.num_heads, -1)
        sampling_offsets = self.sampling_offsets(query).view(
            batch,
            num_query,
            self.num_heads,
            self.num_levels,
            self.num_points,
            2,
        )
        attention_logits = self.attention_weights(query).view(
            batch,
            num_query,
            self.num_heads,
            self.num_levels,
            self.num_points,
        )

        if reference_points.shape[-1] == 2:
            offset_normalizer = torch.stack(
                [spatial_shapes[..., 1], spatial_shapes[..., 0]], dim=-1
            )
            sampling_locations = (
                reference_points[:, :, None, :, None, :]
                + sampling_offsets / offset_normalizer[None, None, None, :, None, :]
            )
        elif reference_points.shape[-1] == 4:
            sampling_locations = (
                reference_points[:, :, None, :, None, :2]
                + sampling_offsets
                / self.num_points
                * reference_points[:, :, None, :, None, 2:]
                * 0.5
            )
        else:
            raise ValueError("reference_points must end in two or four values")

        if epiphysis_prior is not None:
            prior_locations = sampling_locations
            if valid_ratios is not None:
                expected_shape = (batch, self.num_levels, 2)
                if tuple(valid_ratios.shape) != expected_shape:
                    raise ValueError(
                        "valid_ratios must have shape [batch, num_levels, 2]"
                    )
                prior_locations = prior_locations / valid_ratios[
                    :, None, None, :, None, :
                ].clamp_min(1e-6)

            in_image = ((prior_locations >= 0) & (prior_locations <= 1)).all(
                dim=-1
            )
            sampled_prior = sample_prior_at_locations(
                epiphysis_prior.to(
                    device=prior_locations.device,
                    dtype=torch.float32,
                ),
                prior_locations.float(),
            ).to(dtype=attention_logits.dtype)
            sampled_prior = sampled_prior * in_image.to(sampled_prior.dtype)
            gamma_tensor = torch.as_tensor(
                gamma,
                dtype=attention_logits.dtype,
                device=attention_logits.device,
            )
            if gamma_tensor.numel() != 1:
                raise ValueError("gamma must be a scalar")
            attention_logits = (
                attention_logits - gamma_tensor.clamp_min(0) * sampled_prior
            )

        attention_weights = (
            attention_logits.flatten(-2).softmax(-1).view_as(attention_logits)
        )
        if (IS_CUDA_AVAILABLE and value.is_cuda) or (
            IS_MLU_AVAILABLE and value.is_mlu
        ):
            output = MultiScaleDeformableAttnFunction.apply(
                value,
                spatial_shapes,
                level_start_index,
                sampling_locations,
                attention_weights,
                self.im2col_step,
            )
        else:
            output = multi_scale_deformable_attn_pytorch(
                value,
                spatial_shapes,
                sampling_locations,
                attention_weights,
            )
        output = self.output_proj(output)
        if not self.batch_first:
            output = output.permute(1, 0, 2)
        return self.dropout(output) + identity
