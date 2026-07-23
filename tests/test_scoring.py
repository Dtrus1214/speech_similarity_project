import math

import pytest

from speech_similarity.scoring import (
    aggregate,
    distance_to_similarity,
    duration_mismatch_penalty,
)


def test_identical_duration_has_no_penalty():
    assert duration_mismatch_penalty(15.0, 15.0, 0.15) == pytest.approx(0.0)


def test_duration_penalty_is_symmetric_in_log_space():
    slow = duration_mismatch_penalty(10.0, 20.0, 0.15)
    fast = duration_mismatch_penalty(20.0, 10.0, 0.15)
    assert slow == pytest.approx(fast)
    assert slow == pytest.approx(0.15 * math.log(2.0))


def test_similarity_decreases_with_distance():
    assert distance_to_similarity(0.05, 3.0) > distance_to_similarity(0.20, 3.0)


def test_zero_distance_is_one_hundred():
    assert distance_to_similarity(0.0, 3.0) == pytest.approx(100.0)


def test_aggregation_methods():
    values = [0.10, 0.30, 0.20]
    assert aggregate(values, "median") == pytest.approx(0.20)
    assert aggregate(values, "mean") == pytest.approx(0.20)
    assert aggregate(values, "best") == pytest.approx(0.10)


def test_invalid_alpha_rejected():
    with pytest.raises(ValueError):
        distance_to_similarity(0.1, 0.0)
