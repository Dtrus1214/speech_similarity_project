import numpy as np

from speech_similarity.dtw_compare import compare_feature_sequences


def test_identical_features_have_near_zero_distance():
    rng = np.random.default_rng(7)
    features = rng.normal(size=(40, 12)).astype(np.float32)
    features /= np.maximum(
        np.linalg.norm(features, axis=1, keepdims=True),
        1e-8,
    )

    result = compare_feature_sequences(features, features)

    assert result.acoustic_distance < 1e-7
    assert result.path_length >= len(features)


def test_changed_features_have_greater_distance():
    rng = np.random.default_rng(9)
    first = rng.normal(size=(30, 8)).astype(np.float32)
    second = rng.normal(size=(30, 8)).astype(np.float32)

    first /= np.maximum(np.linalg.norm(first, axis=1, keepdims=True), 1e-8)
    second /= np.maximum(np.linalg.norm(second, axis=1, keepdims=True), 1e-8)

    same = compare_feature_sequences(first, first)
    changed = compare_feature_sequences(first, second)

    assert changed.acoustic_distance > same.acoustic_distance
