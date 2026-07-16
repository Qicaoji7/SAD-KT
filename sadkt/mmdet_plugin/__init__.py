"""Optional MMDetection registrations for the SAD-KT detector stage.

The MMDetection dependencies are imported only when registration is requested,
so the core :mod:`sadkt` package remains usable without MMCV/MMDetection.
"""

from __future__ import annotations


def register_mmdet_modules() -> None:
    """Register the SAD-KT detector, attention, and dataset classes."""
    try:
        from . import dataset as _dataset  # noqa: F401
        from . import detector as _detector  # noqa: F401
    except ImportError as error:
        raise ImportError(
            "The MMDetection adapter requires mmdet 3.1.0 and mmcv 2.0.x"
        ) from error


__all__ = ["register_mmdet_modules"]
