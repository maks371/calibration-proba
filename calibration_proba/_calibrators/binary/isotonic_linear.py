"""Piecewise-linear isotonic calibration and slope optimization."""

from __future__ import annotations

import warnings
from typing import Optional

import numpy as np
from scipy.optimize import LinearConstraint, linprog, minimize

from ...base import BaseCalibrator, check_verbose, to_1d_array
from ._common import _check_pair, _store_score_range
from .isotonic import (
    _isotonic_block_summary,
    _isotonic_blocks,
    _sort_and_aggregate,
    _validate_bins,
)


_MIN_SEGMENT_SLOPE = 1e-8


class IsotonicLinearCalibrator(BaseCalibrator):
    """Piecewise-linear calibration with bins taken from an isotonic fit.

    The scores are first fitted with an isotonic regression (the fit behind
    :class:`IsotonicCalibrator`) capped at ``max_bins`` blocks; the resulting
    data-driven monotone blocks serve as the bins of the mapping. Every block
    gets its own linear function ``f_i(x) = t_i + k_i * (x - s_i)`` passing
    through the block's mean point, so block means are preserved exactly and
    the number of segments is bounded by ``max_bins``.

    The first score of block ``i`` is ``l_i``, and ``r_n`` is the largest
    training score. The vertical gaps are

        d_1     = f_1(l_1) - 0                    (left anchor),
        d_{i+1} = f_{i+1}(l_{i+1}) - f_i(l_{i+1})  (switch point),
        d_{n+1} = 1 - f_n(r_n)                    (right anchor),

    All gaps and slopes must be non-negative, which keeps the mapping
    monotone and inside [0, 1] on the training score range. With multiple
    segments, slopes have an adaptive lower bound of up to 1e-8. Constraints
    with zero gap budget can require some slopes to be zero.
    The elastic-net objective ``alpha * mean(d) + beta * mean(d ** 2)``
    uses the gaps at switch points. With one segment it uses the two anchor
    gaps. For ``beta == 0`` the objective is linear.

    Parameters
    ----------
    max_bins : int or None, default=None
        Maximum number of blocks requested from the isotonic fit.
        None uses all blocks.
    merge_rule : {"ward", "count"}, default="ward"
        Rule used by the isotonic fit to merge its blocks down to
        ``max_bins`` (see :class:`IsotonicCalibrator`).
    alpha : float, default=0.4
        Weight of the L1 part (mean of the gaps).
    beta : float, default=0.6
        Weight of the L2 part (mean of the squared gaps). The defaults
        follow the equal-average-contribution balance for gaps spread
        uniformly over [0, 1]: ``E[d] = 1/2`` and ``E[d^2] = 1/3`` give
        ``beta = 1.5 * alpha``.
    verbose : {0, 1, 2}, default=0
        Progress reporting: 0 is silent, 1 prints the fitted summary,
        2 additionally prints data statistics and solver detail.
    bins : array-like or None, default=None
        Strictly increasing interval edges in [0, 1] covering the training
        scores, with the same interval convention as ``IsotonicCalibrator``.
        With custom bins, ``max_bins`` is ignored.
    """

    _fitted_attrs = ("bin_edges_", "bin_slopes_", "bin_intercepts_")

    def __init__(
        self,
        max_bins: Optional[int] = None,
        merge_rule: str = "ward",
        alpha: float = 0.4,
        beta: float = 0.6,
        verbose: int = 0,
        *,
        bins=None,
    ):
        self.bins = _validate_bins(bins)
        if self.bins is not None:
            max_bins = None
        if max_bins is not None and (
            not isinstance(max_bins, (int, np.integer)) or max_bins < 1
        ):
            raise ValueError(f"max_bins must be a positive integer or None, got {max_bins!r}")
        if merge_rule not in ("ward", "count"):
            raise ValueError(
                f"merge_rule must be 'ward' or 'count', got {merge_rule!r}"
            )
        alpha, beta = float(alpha), float(beta)
        if not (np.isfinite(alpha) and np.isfinite(beta)):
            raise ValueError(
                f"alpha and beta must be finite numbers, got {alpha!r} and {beta!r}"
            )
        if alpha < 0.0 or beta < 0.0:
            raise ValueError(
                f"alpha and beta must be non-negative, got {alpha!r} and {beta!r}"
            )
        if alpha + beta <= 0.0:
            raise ValueError("alpha and beta must not be both zero")
        self.max_bins = None if max_bins is None else int(max_bins)
        self.merge_rule = merge_rule
        self.alpha = alpha
        self.beta = beta
        self.verbose = check_verbose(verbose)

    # ------------------------------------------------------------------ fit
    def fit(self, y_pred, y_true):
        scores, targets = _check_pair(y_pred, y_true)
        data = _sort_and_aggregate(scores, targets)
        self._log(
            2,
            f"fitting on {scores.size} samples, score range "
            f"[{data.unique_scores[0]:.4g}, {data.unique_scores[-1]:.4g}]",
        )

        # bins = blocks of the isotonic fit (monotone by construction)
        block_values, _, spans, n_blocks = _isotonic_blocks(
            data, self.max_bins, self.merge_rule, self.bins,
        )
        block_starts = np.r_[0, np.cumsum(spans[:-1])]
        level_changes = np.r_[True, block_values[1:] != block_values[:-1]]
        block_starts = block_starts[level_changes]
        group_lo = data.unique_scores[block_starts]
        right_bound = data.unique_scores[-1]
        self._log(
            2,
            _isotonic_block_summary(n_blocks, block_starts.size, self.max_bins, self.bins),
        )

        # aggregate the raw observations per block to weight the segments
        block_counts = np.add.reduceat(data.counts, block_starts)
        mean_x = np.add.reduceat(data.score_sums, block_starts) / block_counts
        mean_y = np.add.reduceat(data.target_sums, block_starts) / block_counts

        # a single degenerate block (all scores identical) spans the whole range
        if block_starts.size == 1 and group_lo[0] == right_bound:
            group_lo[0], right_bound = 0.0, 1.0

        self._log(
            2,
            "solver: " + ("elastic-net QP" if self.beta > 0.0 else "linear program"),
        )
        slopes = _solve_gap_slopes(
            group_lo, right_bound, mean_x, mean_y, self.alpha, self.beta
        )
        intercepts = mean_y - slopes * mean_x

        _store_score_range(self, scores, targets, data.order)
        self.bin_edges_ = group_lo[1:]
        self.bin_slopes_ = slopes
        self.bin_intercepts_ = intercepts
        self._log(1, f"fitted {slopes.size} blocks")
        if self.bin_edges_.size:
            edge_left = (
                self.bin_slopes_[:-1] * self.bin_edges_ + self.bin_intercepts_[:-1]
            )
            edge_right = (
                self.bin_slopes_[1:] * self.bin_edges_ + self.bin_intercepts_[1:]
            )
            gaps = edge_right - edge_left
            self._log(
                2, f"segment gaps: mean={gaps.mean():.4g}, max={gaps.max():.4g}"
            )
        return self

    # --------------------------------------------------------------- predict
    def predict(self, y_pred):
        self._check_fitted()
        scores = to_1d_array(y_pred, "y_pred")
        # bin_edges_ holds the FIRST score of every block, so bins are
        # half-open [edge, next_edge): side="right" keeps a score sitting
        # exactly on an edge inside its own block
        bin_ids = np.searchsorted(self.bin_edges_, scores, side="right")
        calibrated = self.bin_slopes_[bin_ids] * scores + self.bin_intercepts_[bin_ids]
        return np.clip(calibrated, 0.0, 1.0)


def _solve_gap_slopes(group_lo, right_bound, mean_x, mean_y, alpha, beta):
    """Segment slopes minimizing the discontinuity gaps (elastic net).

    For groups ``i`` with left border ``l_i`` and mean point ``(s_i, t_i)``
    the mapping is ``f_i(x) = t_i + k_i (x - s_i)``. Each gap between
    adjacent segments is evaluated at their switch point ``l_{i+1}``.
    These gaps and the two anchor gaps are affine in ``k``::

        d = q - M k,   q = (t_1, t_2 - t_1, ..., 1 - t_n),

    where ``M`` is bidiagonal with ``s_i - l_i`` on the diagonal and
    ``l_{i+1} - s_i`` below it, using ``right_bound - s_n`` for the last
    row. For multiple segments the slopes solve::

        min_k  alpha * mean(d_int) + beta * mean(d_int ** 2)
        s.t.   M k <= q,   lower <= k <= upper,

    where ``d_int`` are the interior rows of ``d`` — the gaps between
    adjacent segments only. The anchor rows (to 0 and to 1) stay as
    constraints but are not part of the objective. For ``beta == 0`` the
    problem is a linear program (the interior sum telescopes to
    ``t_n - t_1 - costs @ k``), otherwise a convex QP. Non-negative gaps
    keep adjacent segments ordered, so the whole mapping is monotone and
    stays inside [0, 1] on the training score range. The slope bounds
    favour positive slopes wherever the constraints allow them.
    """
    n_groups = mean_x.size
    q = np.concatenate(([mean_y[0]], np.diff(mean_y), [1.0 - mean_y[-1]]))
    q = np.maximum(q, 0.0)  # guard against tiny negative rounding of diffs

    matrix = np.zeros((n_groups + 1, n_groups))
    matrix[0, 0] = mean_x[0] - group_lo[0]
    for j in range(1, n_groups):
        matrix[j, j - 1] = group_lo[j] - mean_x[j - 1]
        matrix[j, j] = mean_x[j] - group_lo[j]
    matrix[-1, -1] = right_bound - mean_x[-1]

    if n_groups == 1:
        # no interior gaps exist: balance the anchor gaps instead
        with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
            slope = _solve_single_slope(
                matrix[0, 0], matrix[1, 0], q[0], q[1], alpha, beta
            )
        slopes = _feasible_slopes([slope], matrix, q, np.array([[0.0, np.inf]]))
        if slopes is not None:
            return slopes
        warnings.warn(
            "single-block slope solution is invalid; returning zero slopes",
            RuntimeWarning,
            stacklevel=2,
        )
        return np.zeros(n_groups)

    # interior rows only: the gaps between adjacent segments; the anchor
    # rows keep participating through the constraints below
    interior = matrix[1:-1, :]
    q_interior = q[1:-1]
    bounds = _slope_bounds(matrix, q)

    if beta <= 0.0:
        return _solve_lp_slopes(matrix, q, interior.sum(axis=0), bounds)

    n_terms = n_groups - 1

    def objective(slopes):
        gaps = q_interior - interior @ slopes
        return (alpha * gaps.sum() + beta * (gaps * gaps).sum()) / n_terms

    def gradient(slopes):
        gaps = q_interior - interior @ slopes
        return interior.T @ (-alpha - 2.0 * beta * gaps) / n_terms

    result = minimize(
        objective,
        x0=bounds[:, 0].copy(),
        jac=gradient,
        method="SLSQP",
        bounds=bounds,
        constraints=LinearConstraint(matrix, ub=q),
        options={"maxiter": 500, "ftol": 1e-12},
    )
    if result.success:
        slopes = _feasible_slopes(result.x, matrix, q, bounds)
        if slopes is not None:
            return slopes

    warnings.warn(
        "elastic-net slope optimization failed or returned invalid slopes; "
        "falling back to the L1 (linear program) solution",
        RuntimeWarning,
        stacklevel=2,
    )
    return _solve_lp_slopes(matrix, q, interior.sum(axis=0), bounds)


def _slope_bounds(matrix, q):
    """Build feasible slope bounds from the gap constraints."""
    n_groups = matrix.shape[1]
    rows, columns = np.nonzero(matrix > 0.0)
    fixed = np.zeros(n_groups, dtype=bool)
    fixed[columns[q[rows] == 0.0]] = True
    lower = np.where(fixed, 0.0, _MIN_SEGMENT_SLOPE)

    # Reduce lower bounds in rows where their combined contribution exceeds q.
    # Ignoring negative round-off in M makes the bound calculation conservative.
    load = np.bincount(
        rows, weights=matrix[rows, columns] * lower[columns], minlength=q.size
    )
    tight = load > q
    row_scale = np.ones(q.size)
    # Leave room for the solver and for rounding when a row constrains the floor.
    row_scale[tight] = 0.5 * (q[tight] / load[tight])
    scale = np.ones(n_groups)
    np.minimum.at(scale, columns, row_scale[rows])
    return np.column_stack((lower * scale, np.where(fixed, 0.0, np.inf)))


def _solve_lp_slopes(matrix, q, costs, bounds):
    """Pure L1 solution with the same constraints and bounds as the QP."""
    result = linprog(
        -costs, A_ub=matrix, b_ub=q, bounds=bounds, method="highs",
        options={"primal_feasibility_tolerance": 1e-9},
    )
    if result.success:
        slopes = _feasible_slopes(result.x, matrix, q, bounds)
        if slopes is not None:
            return slopes
    warnings.warn(
        "linear-program slope solution failed; returning feasible lower bounds",
        RuntimeWarning,
        stacklevel=2,
    )
    return bounds[:, 0].copy()


def _feasible_slopes(slopes, matrix, q, bounds):
    """Return finite, feasible slopes, clipping round-off at the bounds."""
    if slopes is None:
        return None
    tolerance = 1e-9
    slopes = np.asarray(slopes, dtype=float)
    lower, upper = bounds.T
    if (
        slopes.shape != (matrix.shape[1],)
        or not np.isfinite(slopes).all()
        or np.any(slopes < lower - tolerance)
        or np.any(slopes > upper + tolerance)
    ):
        return None
    slopes = np.clip(slopes, lower, upper)
    with np.errstate(over="ignore", invalid="ignore"):
        used = matrix @ slopes
    if np.isfinite(used).all() and np.all(used <= q + tolerance):
        return slopes
    return None


def _solve_single_slope(a, b, q_left, q_right, alpha, beta):
    """Closed form for a single group.

    Minimizes ``alpha * mean(d) + beta * mean(d ** 2)`` with
    ``d = (q_left - a k, q_right - b k)`` over the feasible interval
    ``k in [0, min(q_left / a, q_right / b)]``.
    """
    if a == 0.0 and b == 0.0:
        return 0.0
    upper = np.inf
    if a > 0.0:
        upper = min(upper, q_left / a)
    if b > 0.0:
        upper = min(upper, q_right / b)
    if beta <= 0.0:
        return float(upper)  # pure L1: maximize (a + b) * k
    c = a + b
    k_star = (alpha * c + 2.0 * beta * (a * q_left + b * q_right)) / (
        2.0 * beta * (a * a + b * b)
    )
    return float(np.clip(k_star, 0.0, upper))
