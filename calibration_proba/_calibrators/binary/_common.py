"""Input checks and fitted score statistics for binary calibrators."""

import numpy as np

from ...base import (
    BIN_POINTS,
    _sorted_quantile,
    calibration_bins,
    check_binary_targets,
    crowded_window,
    to_1d_array,
)


def _check_pair(y_pred, y_true):
    """Validate and align the inputs of a binary calibrator."""
    scores = to_1d_array(y_pred, "y_pred")
    targets = check_binary_targets(y_true)
    if scores.shape != targets.shape:
        raise ValueError(
            f"y_pred and y_true must have the same length, "
            f"got {scores.size} and {targets.size}"
        )
    return scores, targets


def _store_score_range(calibrator, scores, targets, order=None):
    """Remember the training score range, dense-region quantiles, the
    zoom-inset band and the observed 10-quantile-bin points so that
    ``ProbCalib.plot`` can draw the fitted mapping on the trained domain.

    Everything is read off the sorted scores. ``order`` is their stable
    argsort, which the isotonic fits compute anyway; without it the scores
    are sorted here and the targets keep their original order.

    The band is stored in the model archive as a two-float array, with
    NaNs marking its absence.
    """
    if order is None:
        ordered = np.sort(scores)
        bin_scores, bin_targets = scores, targets
    else:
        ordered = scores[order]
        bin_scores, bin_targets = ordered, targets[order]
    band = crowded_window(ordered)
    zoom_band = (
        np.array([np.nan, np.nan]) if band is None
        else np.asarray(band, dtype=float)
    )
    inner = np.linspace(0.0, 1.0, BIN_POINTS + 1)[1:-1]
    edges = np.unique([_sorted_quantile(ordered, q) for q in inner])
    vars(calibrator).update(
        score_min_=float(ordered[0]),
        score_max_=float(ordered[-1]),
        score_q90_=_sorted_quantile(ordered, 0.90),
        score_zoom_band_=zoom_band,
        bin_points_=calibration_bins(bin_scores, bin_targets, edges=edges),
    )
