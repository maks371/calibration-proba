"""Tests for the shared helpers in base.py."""

import numpy as np

from calibration_proba.base import (
    _is_sorted,
    _sorted_quantile,
    calibration_bins,
    crowded_window,
)


def _awkward_scores():
    """Score arrays of the kinds that break shortcuts: continuous, discrete,
    tiny, constant, with quantile edges falling onto the data."""
    rng = np.random.default_rng(21)
    return {
        "continuous": rng.uniform(size=2000),
        "discrete, 2 decimals": np.round(rng.uniform(size=2000), 2),
        "discrete, 1 decimal": np.round(rng.uniform(size=2000), 1),
        "few distinct values": np.repeat(
            [0.05, 0.1, 0.2, 0.3, 0.4, 0.6, 0.7, 0.8, 0.9],
            [30, 30, 40, 60, 90, 110, 70, 40, 30],
        ),
        "edge equals the max": np.array([1.0] * 95 + [0.0] * 5),
        "edge equals the min": np.array([0.0] * 95 + [0.3, 0.5, 0.7, 0.9, 1.0]),
        "two samples": np.array([0.2, 0.8]),
        "single sample": np.array([0.42]),
        "constant scores": np.full(50, 0.42),
    }


def test_is_sorted():
    assert _is_sorted(np.array([1.0]))
    assert _is_sorted(np.array([1.0, 1.0, 2.0]))
    assert not _is_sorted(np.array([2.0, 1.0]))


def test_sorted_quantile_is_numpy_quantile():
    rng = np.random.default_rng(22)
    for n in (1, 2, 3, 7, 10, 11, 100, 257, 1000):
        values = np.sort(rng.uniform(size=n))
        for q in np.linspace(0.0, 1.0, 101):
            assert _sorted_quantile(values, q) == float(np.quantile(values, q))


def test_crowded_window_accepts_sorted_scores():
    rng = np.random.default_rng(23)
    # a dense band with a sparse tail has a window; flat data has none
    crowded = np.concatenate([rng.uniform(0.0, 0.05, 950), rng.uniform(0.05, 0.5, 50)])
    for scores in (crowded, rng.uniform(size=3000), np.round(rng.uniform(size=3000), 1)):
        expected = crowded_window(scores[rng.permutation(scores.size)])
        assert crowded_window(np.sort(scores)) == expected
    assert crowded_window(crowded) is not None
    assert crowded_window(np.array([0.42])) is None


def test_calibration_bins_sorted_scores_match_raw_scores():
    """Summing the sorted scores range by range agrees with binning the raw
    scores one by one, ties included: a score equal to an edge belongs to
    the bin that ends at it."""
    rng = np.random.default_rng(24)
    for name, scores in _awkward_scores().items():
        targets = rng.binomial(1, np.clip(scores, 0.0, 1.0)).astype(float)

        order = np.argsort(scores, kind="stable")
        from_sorted = calibration_bins(scores[order], targets[order])
        shuffle = rng.permutation(scores.size)
        from_raw = calibration_bins(scores[shuffle], targets[shuffle])

        assert np.array_equal(np.isnan(from_sorted), np.isnan(from_raw)), name
        assert np.allclose(from_sorted, from_raw, atol=1e-12, equal_nan=True), name


def test_calibration_bins_with_given_edges():
    rng = np.random.default_rng(25)
    scores = np.round(rng.uniform(size=500), 1)
    targets = rng.binomial(1, scores).astype(float)
    edges = np.unique(np.quantile(scores, np.linspace(0.0, 1.0, 11)[1:-1]))

    assert np.array_equal(
        calibration_bins(scores, targets, edges=edges),
        calibration_bins(scores, targets),
        equal_nan=True,
    )


def test_calibration_bins_keep_every_sample():
    """However many quantile edges collapse, no sample falls out of a bin."""
    scores = np.repeat([0.1, 0.2, 0.3], [1, 5, 1])
    targets = np.array([0.0, 1.0, 1.0, 0.0, 1.0, 0.0, 1.0])   # 0, 3 of 5, 1

    points = calibration_bins(scores, targets)

    assert np.allclose(points[0, :3], [0.1, 0.2, 0.3])
    assert np.allclose(points[1, :3], [0.0, 0.6, 1.0])
    assert np.isnan(points[1, 3:]).all()
