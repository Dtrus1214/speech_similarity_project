from __future__ import annotations

from dataclasses import dataclass

import librosa
import numpy as np
from scipy.spatial.distance import cdist


@dataclass(frozen=True)
class AlignmentResult:
    acoustic_distance: float
    path_length: int


def compare_feature_sequences(
    reference_features: np.ndarray,
    candidate_features: np.ndarray,
) -> AlignmentResult:
    if reference_features.ndim != 2 or candidate_features.ndim != 2:
        raise ValueError("Feature matrices must both be two-dimensional.")
    if reference_features.shape[1] != candidate_features.shape[1]:
        raise ValueError(
            "Feature dimensions differ: "
            f"{reference_features.shape[1]} vs {candidate_features.shape[1]}."
        )
    if reference_features.shape[0] == 0 or candidate_features.shape[0] == 0:
        raise ValueError("Feature matrices cannot be empty.")

    cost_matrix = cdist(
        reference_features,
        candidate_features,
        metric="cosine",
    )
    if not np.isfinite(cost_matrix).all():
        raise ValueError("The feature distance matrix contains invalid values.")

    _, warping_path = librosa.sequence.dtw(
        C=cost_matrix,
        backtrack=True,
    )

    path_length = int(len(warping_path))
    if path_length == 0:
        raise RuntimeError("DTW returned an empty alignment path.")

    local_costs = cost_matrix[
        warping_path[:, 0],
        warping_path[:, 1],
    ]
    acoustic_distance = float(np.mean(local_costs))

    return AlignmentResult(
        acoustic_distance=acoustic_distance,
        path_length=path_length,
    )
