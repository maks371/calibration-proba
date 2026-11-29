"""Classwise application of a single fitted binary calibration mapping."""

from __future__ import annotations

import numpy as np

from ...base import BaseCalibrator, check_class_labels, check_verbose, to_prob_matrix
from ..binary import IsotonicLinearCalibrator, SigmoidCalibrator
from ._common import _store_class_statistics


class _PooledBinaryCalibrator(BaseCalibrator):
    """Multiclass calibration through one 1-D mapping shared by all classes.

    The per-class scores and their one-hot targets are flattened into single
    1-D arrays — every sample contributes ``n_classes`` points ``(p_ij,
    1{j = y_i})`` — on which an ordinary binary calibrator is fitted once.
    The resulting function is shared by every class: ``predict`` applies it
    to each class score independently and then divides every row by its sum,
    restoring a proper distribution (the non-linear mapping generally breaks
    the row normalization the raw scores had).

    Subclasses fit the binary calibrator used for the pooled function,
    available as :attr:`calibrator_`.

    Parameters
    ----------
    verbose : {0, 1, 2}, default=0
        Progress reporting: 0 is silent, 1 prints the pooled-sample
        summary, 2 additionally prints everything the inner binary
        calibrator reports at level 2.
    """

    _fitted_attrs = ("calibrator_",)

    def __init__(self, verbose: int = 0):
        self.verbose = check_verbose(verbose)

    def _fit_binary_calibrator(self, scores, targets):
        """Return the fitted binary calibrator for the pooled data."""
        raise NotImplementedError  # pragma: no cover

    def fit(self, y_pred, y_true):
        probs = to_prob_matrix(y_pred, "y_pred")
        labels = check_class_labels(y_true, *probs.shape)
        pooled_targets = np.zeros(probs.shape, dtype=float)
        pooled_targets[np.arange(labels.size), labels] = 1.0
        pooled_targets = pooled_targets.ravel()
        self._log(
            1,
            f"pooling {probs.shape[0]} samples x {probs.shape[1]} classes "
            f"into {probs.size} scores, positive share "
            f"{pooled_targets.mean():.1%}",
        )
        calibrator = self._fit_binary_calibrator(probs.ravel(), pooled_targets)
        _store_class_statistics(self, probs, labels)
        self.calibrator_ = calibrator
        return self

    def predict(self, y_pred):
        self._check_fitted()
        probs = to_prob_matrix(y_pred, "y_pred", n_classes=self.prob_mean_.size)
        calibrated = self.calibrator_.predict(probs.ravel()).reshape(probs.shape)
        row_sums = calibrated.sum(axis=1, keepdims=True)
        # a row mapped entirely to zero (possible for the clipped isotonic
        # mapping) falls back to the uniform distribution
        depleted = row_sums[:, 0] <= 0.0
        if depleted.any():
            calibrated[depleted] = 1.0 / probs.shape[1]
            row_sums[depleted, 0] = 1.0
        return calibrated / row_sums


class SharedSigmoidCalibrator(_PooledBinaryCalibrator):
    """Multiclass Platt scaling: one sigmoid shared by all classes.

    :class:`~calibration_proba.SigmoidCalibrator` is fitted on the
    pooled per-class scores with a non-negative slope. The same sigmoid is
    applied to every class score, followed by row renormalization. A zero
    slope gives uniform probabilities.

    Parameters
    ----------
    l2 : float, default=1e-6
        L2 penalty on the slope of the shared sigmoid, see
        :class:`~calibration_proba.SigmoidCalibrator`.
    verbose : {0, 1, 2}, default=0
        Progress reporting, see the base class.
    smooth_targets : bool, default=True
        Apply Platt target smoothing to the pooled binary labels.
    """

    def __init__(
        self, l2: float = 1e-6, verbose: int = 0, *, smooth_targets: bool = True
    ):
        # the inner binary calibrator owns the validation; its normalized
        # parameters are mirrored here
        checked = SigmoidCalibrator(l2=l2, smooth_targets=smooth_targets)
        super().__init__(verbose=verbose)
        self.l2 = checked.l2
        self.smooth_targets = checked.smooth_targets

    def _fit_binary_calibrator(self, scores, targets):
        calibrator = SigmoidCalibrator(
            l2=self.l2, verbose=self.verbose, smooth_targets=self.smooth_targets,
            calibrate_logits=False,
        )
        return calibrator._fit(scores, targets, nonnegative_slope=True)


class SharedIsotonicLinearCalibrator(_PooledBinaryCalibrator):
    """Multiclass monotone piecewise-linear calibration shared by all classes.

    :class:`~calibration_proba.IsotonicLinearCalibrator` is fitted on
    the pooled per-class scores, giving a single monotone piecewise-linear
    mapping that is then applied to every class score, followed by row
    renormalization.

    Parameters
    ----------
    max_bins : int or None, default=10
        Maximum number of blocks requested from the isotonic fit.
        None uses all blocks.
    merge_rule : {"ward", "count"}, default="ward"
        Rule used by the isotonic fit to merge its blocks down to
        ``max_bins``.
    alpha : float, default=0.4
        Weight of the L1 part of the gap objective.
    beta : float, default=0.6
        Weight of the L2 part of the gap objective.
    verbose : {0, 1, 2}, default=0
        Progress reporting, see the base class.
    """

    def __init__(
        self,
        max_bins: int | None = 10,
        merge_rule: str = "ward",
        alpha: float = 0.4,
        beta: float = 0.6,
        verbose: int = 0,
    ):
        # the inner binary calibrator owns the validation; its normalized
        # parameters are mirrored here
        checked = IsotonicLinearCalibrator(
            max_bins=max_bins, merge_rule=merge_rule, alpha=alpha, beta=beta
        )
        super().__init__(verbose=verbose)
        self.max_bins = checked.max_bins
        self.merge_rule = checked.merge_rule
        self.alpha = checked.alpha
        self.beta = checked.beta

    def _fit_binary_calibrator(self, scores, targets):
        return IsotonicLinearCalibrator(
            max_bins=self.max_bins,
            merge_rule=self.merge_rule,
            alpha=self.alpha,
            beta=self.beta,
            verbose=self.verbose,
        ).fit(scores, targets)
