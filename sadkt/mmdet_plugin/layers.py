"""Transformer encoder layers using the epiphysis-aware attention op.

The layer construction follows OpenMMLab MMDetection 3.1.0 (Apache-2.0).
"""

from mmcv.cnn import build_norm_layer
from mmcv.cnn.bricks.transformer import FFN
from mmengine.model import ModuleList
from mmdet.models.layers import (
    DeformableDetrTransformerEncoder,
    DeformableDetrTransformerEncoderLayer,
)

from .attention import EpiphysisAwareMultiScaleDeformableAttention


class EpiphysisAwareEncoderLayer(DeformableDetrTransformerEncoderLayer):
    def _init_layers(self) -> None:
        self.self_attn = EpiphysisAwareMultiScaleDeformableAttention(
            **self.self_attn_cfg
        )
        self.embed_dims = self.self_attn.embed_dims
        self.ffn = FFN(**self.ffn_cfg)
        self.norms = ModuleList(
            [
                build_norm_layer(self.norm_cfg, self.embed_dims)[1]
                for _ in range(2)
            ]
        )


class EpiphysisAwareEncoder(DeformableDetrTransformerEncoder):
    def _init_layers(self) -> None:
        self.layers = ModuleList(
            [EpiphysisAwareEncoderLayer(**self.layer_cfg) for _ in range(self.num_layers)]
        )
        self.embed_dims = self.layers[0].embed_dims
