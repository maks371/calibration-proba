"""Isotonic calibration and block operations shared by the isotonic fits."""

from __future__ import annotations

import heapq
from typing import NamedTuple, Optional

import numpy as np
from scipy.optimize import isotonic_regression

from ...base import BaseCalibrator, check_verbose, to_1d_array
from ._common import _check_pair, _store_score_range


class _ScoreAggregates(NamedTuple):
    """Training scores sorted ascending and summed up per unique score."""

    order: np.ndarray          # stable argsort of the scores as they were given
    unique_scores: np.ndarray  # the distinct scores, ascending
    counts: np.ndarray         # observations behind each unique score
    score_sums: np.ndarray     # sum of the scores behind each unique score
    target_sums: np.ndarray    # sum of the targets behind each unique score


def _sort_and_aggregate(scores, targets) -> _ScoreAggregates:
    """Sort by score and aggregate per unique score: the first step of every
    isotonic fit, done once and shared by the fits and the plot statistics."""
    order = np.argsort(scores, kind="stable")
    sorted_scores = scores[order]
    sorted_targets = targets[order]
    unique_scores, first_idx = np.unique(sorted_scores, return_index=True)
    return _ScoreAggregates(
        order=order,
        unique_scores=unique_scores,
        counts=np.diff(np.append(first_idx, sorted_scores.size)).astype(float),
        score_sums=np.add.reduceat(sorted_scores, first_idx),
        target_sums=np.add.reduceat(sorted_targets, first_idx),
    )


def _validate_bins(bins):
    """Validate the initial interval edges of a binary isotonic fit."""
    if bins is None:
        return None
    edges = np.asarray(bins)
    if edges.ndim != 1 or edges.size < 2:
        raise ValueError("bins must be a 1-D array with at least two edges")
    edges = to_1d_array(edges, "bins")
    if np.any(edges[1:] <= edges[:-1]):
        raise ValueError("bins must be strictly increasing")
    return edges.copy()


class IsotonicCalibrator(BaseCalibrator):
    """Isotonic calibration: a non-decreasing step/linear interpolation.

    Duplicate scores are aggregated, the monotone fit comes from the pool
    adjacent violators algorithm as implemented by
    :func:`scipy.optimize.isotonic_regression`, and prediction is a linear
    interpolation between the fitted thresholds. Input scores in [0, 1]
    outside the observed score range use the nearest fitted value.

    When ``max_bins`` is set, the number of blocks (maximal runs of equal
    value) of the monotone fit is capped: blocks are merged pairwise, each
    fusion replacing the pair with its weighted average. Monotonicity is
    preserved by construction, so only the choice of the pair matters.

    Parameters
    ----------
    max_bins : int, optional
        Maximum number of blocks in the fitted mapping. ``None`` (default)
        keeps the unrestricted isotonic fit.
    merge_rule : {"ward", "count"}, default="ward"
        Which blocks to merge when the fit has more blocks than
        ``max_bins``:

        - ``"ward"`` — merge the adjacent pair whose fusion increases the
          weighted squared error the least;
        - ``"count"`` — merge the block with the fewest observations into
          its lighter neighbour (ties resolved to the left).
    verbose : {0, 1, 2}, default=0
        Progress reporting: 0 is silent, 1 prints the fitted summary,
        2 additionally prints the block counts before and after merging.
    bins : array-like or None, default=None
        Strictly increasing interval edges in [0, 1] covering the training
        scores. Right edges are included in their interval, and the first
        interval includes its left edge. Empty intervals are skipped.
        With custom bins, ``max_bins`` is ignored.
    """

    _fitted_attrs = ("X_thresholds_", "y_thresholds_")

    def __init__(
        self,
        max_bins: Optional[int] = None,
        merge_rule: str = "ward",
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
            raise ValueError(
                f"max_bins must be a positive integer or None, got {max_bins!r}"
            )
        if merge_rule not in ("ward", "count"):
            raise ValueError(
                f"merge_rule must be 'ward' or 'count', got {merge_rule!r}"
            )
        self.max_bins = max_bins
        self.merge_rule = merge_rule
        self.verbose = check_verbose(verbose)

    def fit(self, y_pred, y_true):
        scores, targets = _check_pair(y_pred, y_true)
        data = _sort_and_aggregate(scores, targets)
        self._log(
            2,
            f"fitting on {scores.size} samples, score range "
            f"[{data.unique_scores[0]:.4g}, {data.unique_scores[-1]:.4g}], "
            f"{data.unique_scores.size} unique scores",
        )

        block_values, _, spans, n_blocks = _isotonic_blocks(
            data, self.max_bins, self.merge_rule, self.bins,
        )
        self._log(
            2,
            _isotonic_block_summary(n_blocks, block_values.size, self.max_bins, self.bins),
        )
        x_thresholds = data.unique_scores.astype(float)
        y_thresholds = np.repeat(block_values, spans)
        _store_score_range(self, scores, targets, data.order)
        self.X_thresholds_, self.y_thresholds_ = x_thresholds, y_thresholds
        self._log(1, f"fitted {block_values.size} blocks")
        return self

    def predict(self, y_pred):
        self._check_fitted()
        scores = to_1d_array(y_pred, "y_pred")
        return np.interp(scores, self.X_thresholds_, self.y_thresholds_)


def _isotonic_blocks(data: _ScoreAggregates, max_blocks, merge_rule, bins=None):
    """Blocks of the isotonic fit over the aggregated scores.

    Returns block values, weights, spans in unique scores and the number of
    blocks before any cap. Custom bins are pooled without a cap.
    """
    counts, target_sums = data.counts, data.target_sums
    if bins is not None:
        scores = data.unique_scores
        if scores[0] < bins[0] or scores[-1] > bins[-1]:
            raise ValueError("bins must cover the full range of training scores")
        cuts = np.searchsorted(scores, bins[1:-1], side="right")
        bounds = np.unique(np.r_[0, cuts, scores.size])  # skip empty bins
        counts = np.add.reduceat(counts, bounds[:-1])
        target_sums = np.add.reduceat(target_sums, bounds[:-1])

    values, weights, spans = _pool_violator_blocks(target_sums / counts, counts)
    n_blocks = values.size
    if bins is not None:
        # Convert spans in the initial bins back to spans in unique scores.
        spans = np.diff(bounds[np.cumsum(spans)], prepend=0)
    elif max_blocks is not None and n_blocks > max_blocks:
        values, weights, spans = _merge_monotone_blocks(
            values, weights, spans, max_blocks, merge_rule
        )
    return values, weights, spans, n_blocks


def _isotonic_block_summary(pav_blocks, fitted_blocks, max_bins, bins):
    if bins is not None:
        status = "max_bins skipped because custom bins were provided"
    elif max_bins is None:
        status = "max_bins not set"
    elif pav_blocks > max_bins:
        status = f"max_bins={max_bins} applied"
    else:
        status = f"max_bins={max_bins} not needed"
    return f"blocks after PAV: {pav_blocks} -> {fitted_blocks} fitted ({status})"


def _pool_violator_blocks(values, weights):
    """Pool adjacent violators for the isotonic fit.

    The fit comes from :func:`scipy.optimize.isotonic_regression`. Returns
    ``(block_values, block_weights, spans)`` where ``spans[i]`` unique-x
    points share the constant value ``block_values[i]`` and
    ``block_weights[i]`` counts the observations behind that block. A block
    is a maximal run of equal value: neighbours with the same value form one
    block.
    """
    result = isotonic_regression(values, weights=weights)
    return result.x[result.blocks[:-1]], result.weights, np.diff(result.blocks)


def _merge_monotone_blocks(values, weights, spans, max_blocks, merge_rule):
    """Merge adjacent blocks of a monotone sequence until ``max_blocks`` remain.

    Every fusion replaces a neighbouring pair with its weighted average,
    which cannot break monotonicity of an already non-decreasing sequence, so
    only the choice of the pair matters. Blocks live in doubly linked dicts;
    stale heap entries are filtered through per-block version counters, which
    keeps the whole merge at O(B log B).

    ``merge_rule="ward"`` always fuses the pair with the smallest increase of
    the weighted squared error,

        cost(a, b) = w_a * w_b / (w_a + w_b) * (m_b - m_a) ** 2,

    while ``merge_rule="count"`` fuses the lightest block into its lighter
    neighbour. Ties are broken to the left in both rules.
    """
    if values.size <= max_blocks:
        return values, weights, spans

    block_value = {i: float(v) for i, v in enumerate(values)}
    block_weight = {i: float(w) for i, w in enumerate(weights)}
    block_span = {i: int(s) for i, s in enumerate(spans)}
    n_blocks = values.size
    left = {i: i - 1 for i in range(n_blocks)}
    right = {i: i + 1 for i in range(n_blocks)}
    left[0] = -1
    right[n_blocks - 1] = -1
    version = {i: 0 for i in range(n_blocks)}

    def fuse(index, neighbour):
        """Merge ``neighbour`` (right of ``index``) into ``index``."""
        total = block_weight[index] + block_weight[neighbour]
        block_value[index] = (
            block_value[index] * block_weight[index]
            + block_value[neighbour] * block_weight[neighbour]
        ) / total
        block_weight[index] = total
        block_span[index] += block_span[neighbour]
        after = right[neighbour]
        right[index] = after
        if after != -1:
            left[after] = index
        version[index] += 1
        version[neighbour] += 1
        del block_value[neighbour], block_weight[neighbour], block_span[neighbour]

    if merge_rule == "ward":

        def pair_cost(index):
            neighbour = right[index]
            w_a, w_b = block_weight[index], block_weight[neighbour]
            return (w_a * w_b / (w_a + w_b)) * (
                block_value[neighbour] - block_value[index]
            ) ** 2

        heap = [
            (pair_cost(i), i, version[i], right[i], version[right[i]])
            for i in range(n_blocks - 1)
        ]
        heapq.heapify(heap)
        while len(block_value) > max_blocks:
            _, index, ver, neighbour, ver_nb = heapq.heappop(heap)
            if version.get(index) != ver or version.get(neighbour) != ver_nb:
                continue  # stale entry: one of the blocks has changed since
            fuse(index, neighbour)
            for a, b in ((left[index], index), (index, right[index])):
                if a != -1 and b != -1:
                    heapq.heappush(heap, (pair_cost(a), a, version[a], b, version[b]))
    else:  # "count"
        heap = [(block_weight[i], i, version[i]) for i in range(n_blocks)]
        heapq.heapify(heap)
        while len(block_value) > max_blocks:
            _, index, ver = heapq.heappop(heap)
            if version.get(index) != ver:
                continue  # stale entry: the block has changed since
            neighbours = [nb for nb in (left[index], right[index]) if nb != -1]
            partner = min(neighbours, key=lambda nb: (block_weight[nb], nb))
            if partner < index:
                fuse(partner, index)  # the left block of the pair survives
                survivor = partner
            else:
                fuse(index, partner)
                survivor = index
            heapq.heappush(
                heap, (block_weight[survivor], survivor, version[survivor])
            )

    order = sorted(block_value)
    return (
        np.array([block_value[i] for i in order]),
        np.array([block_weight[i] for i in order]),
        np.array([block_span[i] for i in order], dtype=int),
    )
