"""Detection metrics specific to epiphyseal false positives."""

from __future__ import annotations

import torch
from torch import Tensor


def box_iou(boxes_a: Tensor, boxes_b: Tensor) -> Tensor:
    """Pairwise IoU for boxes in ``xyxy`` format."""
    if boxes_a.ndim != 2 or boxes_b.ndim != 2 or boxes_a.shape[1:] != (4,) or boxes_b.shape[1:] != (4,):
        raise ValueError("boxes must have shape [N, 4]")
    top_left = torch.maximum(boxes_a[:, None, :2], boxes_b[None, :, :2])
    bottom_right = torch.minimum(boxes_a[:, None, 2:], boxes_b[None, :, 2:])
    intersection = (bottom_right - top_left).clamp_min(0).prod(-1)
    area_a = (boxes_a[:, 2:] - boxes_a[:, :2]).clamp_min(0).prod(-1)
    area_b = (boxes_b[:, 2:] - boxes_b[:, :2]).clamp_min(0).prod(-1)
    union = area_a[:, None] + area_b[None, :] - intersection
    return intersection / union.clamp_min(torch.finfo(boxes_a.dtype).eps)


def epiphyseal_false_positive_rate(
    predicted_boxes: Tensor,
    ground_truth_boxes: Tensor,
    epiphysis_mask: Tensor,
    *,
    iou_threshold: float = 0.5,
    prior_threshold: float = 0.5,
) -> Tensor:
    """Fraction of false-positive centers falling in epiphyseal regions."""
    if epiphysis_mask.ndim != 2:
        raise ValueError("epiphysis_mask must have shape [height, width]")
    if len(predicted_boxes) == 0:
        return epiphysis_mask.new_tensor(0.0)
    if len(ground_truth_boxes) == 0:
        false_positive = torch.ones(len(predicted_boxes), dtype=torch.bool, device=predicted_boxes.device)
    else:
        false_positive = box_iou(predicted_boxes, ground_truth_boxes).amax(dim=1) < iou_threshold
    false_boxes = predicted_boxes[false_positive]
    if len(false_boxes) == 0:
        return epiphysis_mask.new_tensor(0.0)
    centers = (false_boxes[:, :2] + false_boxes[:, 2:]) / 2
    height, width = epiphysis_mask.shape
    x = centers[:, 0].round().long().clamp(0, width - 1)
    y = centers[:, 1].round().long().clamp(0, height - 1)
    return (epiphysis_mask[y, x] >= prior_threshold).float().mean()
