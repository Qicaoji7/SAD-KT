"""Radiograph loading, preprocessing, and paired restoration datasets."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch import Tensor
from torch.utils.data import Dataset

from .degradation import apply_synthetic_degradation


def load_radiograph(path: str | Path) -> np.ndarray:
    """Load a DICOM or conventional image as a floating-point array."""
    path = Path(path)
    if path.suffix.lower() in {".dcm", ".dicom"}:
        try:
            import pydicom
        except ImportError as error:
            raise ImportError("Install sad-kt[dicom] to read DICOM files") from error
        dataset = pydicom.dcmread(path)
        image = dataset.pixel_array.astype(np.float32)
        slope = float(getattr(dataset, "RescaleSlope", 1.0))
        intercept = float(getattr(dataset, "RescaleIntercept", 0.0))
        image = image * slope + intercept
        if getattr(dataset, "PhotometricInterpretation", "") == "MONOCHROME1":
            image = image.max() - image
        return image
    return np.asarray(Image.open(path).convert("F"), dtype=np.float32)


def percentile_rescale(image: np.ndarray) -> np.ndarray:
    """Map the 1st and 99th percentiles to the unit interval."""
    lower, upper = np.percentile(image, (1.0, 99.0))
    if not np.isfinite(lower) or not np.isfinite(upper) or upper <= lower:
        raise ValueError("radiograph has no usable intensity range")
    return np.clip((image - lower) / (upper - lower), 0.0, 1.0).astype(np.float32)


def resize_and_pad(image: np.ndarray, size: int = 512) -> np.ndarray:
    """Bicubically resize while preserving aspect ratio, then zero-pad."""
    if image.ndim != 2:
        raise ValueError("expected a single-channel radiograph")
    height, width = image.shape
    scale = size / max(height, width)
    resized_height = max(1, round(height * scale))
    resized_width = max(1, round(width * scale))
    pil = Image.fromarray(image, mode="F")
    resized = np.asarray(
        pil.resize((resized_width, resized_height), resample=Image.Resampling.BICUBIC),
        dtype=np.float32,
    )
    output = np.zeros((size, size), dtype=np.float32)
    top = (size - resized_height) // 2
    left = (size - resized_width) // 2
    output[top : top + resized_height, left : left + resized_width] = resized
    return output


def preprocess_radiograph(
    path: str | Path,
    *,
    size: int = 512,
    mean: float = 0.5,
    std: float = 0.25,
) -> Tensor:
    """Apply the preprocessing contract reported in the manuscript."""
    if std <= 0:
        raise ValueError("std must be positive")
    image = resize_and_pad(percentile_rescale(load_radiograph(path)), size=size)
    return torch.from_numpy(image).unsqueeze(0).sub(mean).div(std)


class PairedRadiographDataset(Dataset[dict[str, Any]]):
    """JSONL dataset for conditional diffusion training.

    Each line requires ``clean_image``, ``age_years``, and ``site_id``. An
    optional ``degraded_image`` supplies a paired acquisition. If omitted, the
    fixed synthetic-degradation family from the paper is sampled online.
    """

    def __init__(
        self,
        manifest: str | Path,
        *,
        image_size: int = 512,
        mean: float = 0.5,
        std: float = 0.25,
    ) -> None:
        self.manifest_path = Path(manifest)
        self.root = self.manifest_path.parent
        self.records = [
            json.loads(line)
            for line in self.manifest_path.read_text().splitlines()
            if line.strip()
        ]
        if not self.records:
            raise ValueError("manifest is empty")
        self.image_size = image_size
        self.mean = mean
        self.std = std

    def __len__(self) -> int:
        return len(self.records)

    def _resolve(self, value: str) -> Path:
        path = Path(value)
        return path if path.is_absolute() else self.root / path

    def __getitem__(self, index: int) -> dict[str, Any]:
        record = self.records[index]
        clean = preprocess_radiograph(
            self._resolve(record["clean_image"]),
            size=self.image_size,
            mean=self.mean,
            std=self.std,
        )
        if record.get("degraded_image"):
            degraded = preprocess_radiograph(
                self._resolve(record["degraded_image"]),
                size=self.image_size,
                mean=self.mean,
                std=self.std,
            )
        else:
            kernel_sizes = (5, 9, 13)
            kernel_index = int(torch.randint(0, len(kernel_sizes), ()).item())
            degraded = apply_synthetic_degradation(
                clean.unsqueeze(0),
                kernel_size=kernel_sizes[kernel_index],
                angle_radians=float(torch.rand(()).item() * 2 * math.pi),
                intensity_sigma=float(1.0 + 4.0 * torch.rand(()).item()),
                gaussian_noise_std=float(0.005 + 0.015 * torch.rand(()).item()),
            ).squeeze(0)
        return {
            "clean": clean,
            "degraded": degraded,
            "age_years": torch.tensor(float(record["age_years"]), dtype=torch.float32),
            "site_id": torch.tensor(int(record.get("site_id", 0)), dtype=torch.long),
            "patient_id": str(record.get("patient_id", "")),
        }


def resize_mask(mask: Tensor, size: tuple[int, int]) -> Tensor:
    """Resize a mask with bilinear interpolation for probability priors."""
    if mask.ndim == 2:
        mask = mask[None, None]
    elif mask.ndim == 3:
        mask = mask[:, None]
    return F.interpolate(mask.float(), size=size, mode="bilinear", align_corners=False)
