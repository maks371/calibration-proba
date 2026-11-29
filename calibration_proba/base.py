"""Shared building blocks for all calibrators: the base class and input checks."""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np


_LOG_EPS = 1e-12


def _log_probabilities(probabilities: np.ndarray) -> np.ndarray:
    """Take logarithms after flooring small probabilities."""
    return np.log(np.clip(probabilities, _LOG_EPS, None))


class NotFittedError(RuntimeError):
    """Raised when :meth:`predict` is called before :meth:`fit`."""


class BaseCalibrator(ABC):
    """Minimal scikit-learn style contract shared by every calibrator.

    Subclasses implement ``fit(y_pred, y_true)`` and ``predict(y_pred)`` and
    declare the attributes that appear after a successful fit in
    ``_fitted_attrs`` so that unfitted usage is reported consistently.
    """

    #: names of the attributes a successful ``fit`` must define
    _fitted_attrs: tuple = ()

    #: verbosity of the progress output: 0 — silent, 1 — key milestones,
    #: 2 — additional data and solver detail
    verbose: int = 0

    @abstractmethod
    def fit(self, y_pred, y_true):
        """Estimate calibration parameters from model scores in [0, 1]."""

    @abstractmethod
    def predict(self, y_pred):
        """Map scores in [0, 1] to calibrated probabilities."""

    def _log(self, level: int, message: str) -> None:
        """Print ``message`` to stdout when ``verbose`` reaches ``level``.

        All progress output of the library flows through this single
        method (the scikit-learn ``verbose`` convention), so changing the
        destination later would be a one-line edit.
        """
        if self.verbose >= level:
            print(f"[{type(self).__name__}] {message}")

    def _check_fitted(self):
        missing = [name for name in self._fitted_attrs if not hasattr(self, name)]
        if missing:
            raise NotFittedError(
                f"{type(self).__name__} is not fitted yet: call "
                f"fit(y_pred, y_true) before predict(). "
                f"Missing attributes: {missing}"
            )


def _validate_score_values(arr, name: str) -> np.ndarray:
    """Check real, finite values in [0, 1] and return them as floats."""
    if arr.dtype.kind in "cmM":
        raise ValueError(f"{name} must contain real values in [0, 1]")
    if arr.dtype.kind not in "biuf":
        try:
            arr = arr.astype(float)
        except (TypeError, ValueError, OverflowError) as error:
            raise ValueError(f"{name} must contain real values in [0, 1]") from error
    if not np.isfinite(arr).all():
        raise ValueError(f"{name} must contain only finite values")
    if np.any((arr < 0.0) | (arr > 1.0)):
        raise ValueError(f"{name} must contain only values in [0, 1]")
    return arr.astype(float, copy=False)


def to_1d_array(values, name: str) -> np.ndarray:
    """Validate a 1-D array of scores or binary targets in [0, 1]."""
    arr = np.asarray(values)
    if arr.ndim == 2 and min(arr.shape) == 1:
        arr = arr.ravel()
    if arr.ndim != 1:
        raise ValueError(
            f"{name} must be 1-dimensional, got shape {arr.shape}"
        )
    if arr.size == 0:
        raise ValueError(f"{name} must not be empty")
    return _validate_score_values(arr, name)


def check_binary_targets(values) -> np.ndarray:
    """Validate targets of a binary task: a 1-D array of zeros and ones."""
    arr = to_1d_array(values, "y_true")
    if not np.isin(arr, (0.0, 1.0)).all():
        raise ValueError("y_true for a binary task must contain only 0 and 1")
    return arr


def to_prob_matrix(values, name: str, *, n_classes=None) -> np.ndarray:
    """Validate scores in [0, 1] of shape (n_samples, n_classes)."""
    arr = np.asarray(values)
    if arr.ndim != 2:
        raise ValueError(
            f"{name} must be a 2-D array of shape (n_samples, n_classes), "
            f"got shape {arr.shape}"
        )
    if arr.shape[0] == 0:
        raise ValueError(f"{name} must not be empty")
    if n_classes is not None and arr.shape[1] != n_classes:
        raise ValueError(
            f"{name} must have {n_classes} class columns, got {arr.shape[1]}"
        )
    if arr.shape[1] < 2:
        raise ValueError(f"{name} must have at least two class columns")
    return _validate_score_values(arr, name)


def check_class_labels(values, n_samples: int, n_classes: int) -> np.ndarray:
    """Validate multiclass targets against the shape of the score matrix."""
    arr = np.asarray(values)
    if arr.ndim == 2 and arr.shape[1] == 1:
        arr = arr[:, 0]
    if arr.ndim != 1 and (arr.ndim != 2 or arr.shape[1] != n_classes):
        raise ValueError(
            "y_true must be a label vector or a one-hot matrix with "
            f"{n_classes} columns, got shape {arr.shape}"
        )
    if arr.shape[0] != n_samples:
        raise ValueError(
            "y_true and the score matrix must have the same number of samples, "
            f"got {arr.shape[0]} and {n_samples}"
        )
    if arr.dtype.kind in "cmM":
        raise ValueError("y_true must contain real values")
    if arr.dtype.kind not in "biuf":
        try:
            arr = arr.astype(float)
        except (TypeError, ValueError, OverflowError) as error:
            raise ValueError("y_true must contain real values") from error
    if not np.isfinite(arr).all():
        raise ValueError("y_true must contain only finite values")
    if arr.ndim == 2:
        if not np.isin(arr, (0, 1)).all() or not (arr.sum(axis=1) == 1).all():
            raise ValueError("y_true one-hot rows must each contain exactly one 1")
        return arr.argmax(axis=1)
    if arr.dtype.kind == "f" and not (arr == np.trunc(arr)).all():
        raise ValueError("y_true must contain integer class labels")
    lo, hi = arr.min(), arr.max()
    if lo < 0 or hi >= n_classes:
        raise ValueError(
            f"class labels must be within [0, {n_classes - 1}], "
            f"got [{lo:g}, {hi:g}]"
        )
    return arr.astype(int)


def check_verbose(value) -> int:
    """Validate the verbosity level: 0 (silent), 1 (key steps), 2 (detail)."""
    if value not in (0, 1, 2):
        raise ValueError(f"verbose must be 0, 1 or 2, got {value!r}")
    return int(value)


# ------------------------------------------------------------------ plot util
#: zoom-inset triggers when the tightest band holding this share of scores
#: occupies less than this fraction of the plotted score axis — softened to
#: a third so that dense bands with many small details (PD-style scores
#: behind a many-block staircase, for instance) earn the inset as well
CROWDED_MASS = 0.90
CROWDED_WIDTH = 0.30


def _is_sorted(values) -> bool:
    """Whether the 1-D array is in non-decreasing order."""
    return bool(np.all(values[:-1] <= values[1:]))


def crowded_window(scores):
    """Narrowest band holding ``CROWDED_MASS`` of the scores, if usable.

    A zoom inset earns its place only when the curve is unreadable on the
    main axes: a tight band holding almost the whole mass stretched over a
    long sparse tail (mean score around 0.01 with some scores up to 0.5 is
    the typical case). Returns the band bounds so the inset can frame the
    dense region itself instead of a fixed ``[min, q90]`` guess, or ``None``
    when the band has zero width or still spans a readable share of the axis.

    Already sorted scores are used as they are, without a second sort.
    """
    ordered = np.asarray(scores, dtype=float).ravel()
    if not _is_sorted(ordered):
        ordered = np.sort(ordered)
    span = float(ordered[-1] - ordered[0])
    if span <= 0.0:
        return None
    k = int(round(CROWDED_MASS * ordered.size))
    k = min(max(k, 1), ordered.size - 1)
    widths = ordered[k - 1:] - ordered[:ordered.size - k + 1]
    end = int(np.argmin(widths))
    lo, hi = float(ordered[end]), float(ordered[end + k - 1])
    if 0.0 < hi - lo < CROWDED_WIDTH * span:
        return lo, hi
    return None


def _sorted_quantile(sorted_values, q: float) -> float:
    """``np.quantile(sorted_values, q)`` for an already sorted array.

    The linear method of NumPy read off by index: the value at the virtual
    index ``q * (n - 1)``, interpolated between its two neighbours — no
    partition of the data.
    """
    virtual = q * (sorted_values.size - 1)
    lower = int(np.floor(virtual))
    gamma = virtual - lower
    upper = min(lower + 1, sorted_values.size - 1)
    a, b = sorted_values[lower], sorted_values[upper]
    return float(b - (b - a) * (1.0 - gamma) if gamma >= 0.5 else a + (b - a) * gamma)


#: number of quantile bins behind the observed bin points on mapping plots
BIN_POINTS = 10

_RELIABILITY_BINS = 10


def _bin_stats(scores, targets, n_bins, strategy):
    """Return per-bin mean scores, target rates, shares, and display extents."""
    scores = np.asarray(scores, dtype=float)
    edges = _bin_edges(scores, n_bins, strategy)
    bin_ids = np.searchsorted(edges, scores, side="left")
    n_groups = edges.size + 1
    counts = np.bincount(bin_ids, minlength=n_groups).astype(float)
    score_sums = np.bincount(bin_ids, weights=scores, minlength=n_groups)
    target_sums = np.bincount(bin_ids, weights=targets, minlength=n_groups)
    keep = counts > 0
    bin_lo = np.concatenate(([scores.min()], edges))
    bin_hi = np.concatenate((edges, [scores.max()]))
    return (
        score_sums[keep] / counts[keep],
        target_sums[keep] / counts[keep],
        counts[keep] / counts.sum(),
        bin_lo[keep],
        bin_hi[keep],
    )


def _bin_edges(scores, n_bins, strategy):
    if strategy not in ("quantile", "uniform"):
        raise ValueError(f"strategy must be 'quantile' or 'uniform', got {strategy!r}")
    if n_bins < 2:
        return np.empty(0)
    if strategy == "quantile":
        quantiles = np.linspace(0.0, 1.0, n_bins + 1)[1:-1]
        edges = np.quantile(scores, quantiles)
    else:
        edges = np.linspace(scores.min(), scores.max(), n_bins + 1)[1:-1]
    return np.unique(edges)


def _binned_ece(mean_scores, mean_targets, shares):
    return float((shares * np.abs(mean_targets - mean_scores)).sum())


def calibration_bins(scores, targets, n_bins: int = BIN_POINTS, edges=None):
    """Per-quantile-bin mean score and target rate as a ``(2, n_bins)`` array.

    Row 0 holds the mean score of every bin, row 1 the observed target rate.
    Duplicate quantile edges collapse into fewer bins; unused columns are
    padded with NaN so the shape stays stable for the ``.npz`` state.

    ``edges`` are the bin borders; by default the ``n_bins``-quantile edges of
    the scores. A score equal to an edge belongs to the bin that ends at it.
    Sorted scores (with ``targets`` aligned to them) are summed up range by
    range instead of being searched bin by bin.
    """
    scores = np.asarray(scores, dtype=float).ravel()
    targets = np.asarray(targets, dtype=float).ravel()
    if edges is None:
        inner = np.linspace(0.0, 1.0, n_bins + 1)[1:-1]
        edges = np.unique(np.quantile(scores, inner))
    edges = np.asarray(edges)
    n_groups = edges.size + 1
    if _is_sorted(scores):
        # every bin is a contiguous range of the sorted scores; "right"
        # keeps a score equal to an edge in the bin that ends at it
        starts = np.concatenate(([0], np.searchsorted(scores, edges, side="right")))
        counts = np.diff(np.append(starts, scores.size)).astype(float)
        non_empty = counts > 0
        score_sums = np.zeros(n_groups)
        target_sums = np.zeros(n_groups)
        # empty bins have no range to sum over
        score_sums[non_empty] = np.add.reduceat(scores, starts[non_empty])
        target_sums[non_empty] = np.add.reduceat(targets, starts[non_empty])
    else:
        bin_ids = np.searchsorted(edges, scores, side="left")
        counts = np.bincount(bin_ids, minlength=n_groups).astype(float)
        score_sums = np.bincount(bin_ids, weights=scores, minlength=n_groups)
        target_sums = np.bincount(bin_ids, weights=targets, minlength=n_groups)
    keep = counts > 0
    out = np.full((2, n_bins), np.nan)
    n_kept = int(keep.sum())
    out[0, :n_kept] = score_sums[keep] / counts[keep]
    out[1, :n_kept] = target_sums[keep] / counts[keep]
    return out
