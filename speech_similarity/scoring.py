from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np


def duration_mismatch_penalty(
    reference_duration: float,
    candidate_duration: float,
    weight: float,
) -> float:
    if reference_duration <= 0 or candidate_duration <= 0:
        raise ValueError("Audio durations must be positive.")
    if weight < 0:
        raise ValueError("Duration weight cannot be negative.")

    ratio = candidate_duration / reference_duration
    return float(weight * abs(math.log(ratio)))


def distance_to_similarity(distance: float, alpha: float) -> float:
    if distance < 0:
        raise ValueError("Distance cannot be negative.")
    if alpha <= 0:
        raise ValueError("Alpha must be greater than zero.")

    score = 100.0 * math.exp(-alpha * distance)
    return float(min(100.0, max(0.0, score)))


def aggregate(values: Sequence[float], method: str) -> float:
    if not values:
        raise ValueError("At least one value is required.")

    array = np.asarray(values, dtype=np.float64)
    if method == "median":
        return float(np.median(array))
    if method == "mean":
        return float(np.mean(array))
    if method == "best":
        return float(np.min(array))

    raise ValueError(f"Unsupported aggregation method: {method}")
