"""Deterministic patient-disjoint split construction."""

from __future__ import annotations

import hashlib
from collections.abc import Iterable


def patient_disjoint_split(
    patient_ids: Iterable[str],
    *,
    train_fraction: float = 7 / 9,
    validation_fraction: float = 1 / 9,
    salt: str = "SAD-KT-v1",
) -> dict[str, str]:
    """Assign every patient to one split using a stable SHA-256 bucket."""
    if not 0 < train_fraction < 1:
        raise ValueError("train_fraction must lie in (0, 1)")
    if not 0 < validation_fraction < 1 - train_fraction:
        raise ValueError("validation_fraction leaves no room for the test split")

    assignments: dict[str, str] = {}
    train_cutoff = train_fraction
    validation_cutoff = train_fraction + validation_fraction
    for patient_id in sorted({str(value) for value in patient_ids}):
        digest = hashlib.sha256(f"{salt}:{patient_id}".encode()).digest()
        bucket = int.from_bytes(digest[:8], "big") / 2**64
        if bucket < train_cutoff:
            split = "train"
        elif bucket < validation_cutoff:
            split = "validation"
        else:
            split = "test"
        assignments[patient_id] = split
    return assignments
