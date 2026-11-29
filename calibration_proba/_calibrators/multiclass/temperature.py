"""Temperature scaling for per-class probability matrices."""

from __future__ import annotations

import numpy as np
from scipy.special import log_softmax, softmax

from ...base import (
    BaseCalibrator,
    _log_probabilities,
    check_class_labels,
    check_verbose,
    to_prob_matrix,
)
from .._temperature import _fit_temperature
from ._common import _store_class_statistics


class TemperatureScalingCalibrator(BaseCalibrator):
    """Temperature scaling: a single parameter ``T`` softening the softmax.

    Predicted probabilities are re-normalized as
    ``softmax(log(p) / T)`` with ``T`` fitted by minimizing the negative
    log-likelihood. ``T > 1`` makes an overconfident model less confident,
    ``T < 1`` sharpens an underconfident one. The search is bounded to
    ``T`` in [0.01, 100]. The fit keeps ``T = 1`` when the reduction in
    mean negative log-likelihood is at most 1e-6. A ``RuntimeWarning``
    is raised when the fitted temperature reaches a search bound.

    Parameters
    ----------
    verbose : {0, 1, 2}, default=0
        Progress reporting: 0 is silent, 1 prints the fitted temperature,
        2 additionally prints the negative log-likelihood before and after.
    """

    _fitted_attrs = ("temperature_",)

    def __init__(self, verbose: int = 0):
        self.verbose = check_verbose(verbose)

    def fit(self, y_pred, y_true):
        probs = to_prob_matrix(y_pred, "y_pred")
        labels = check_class_labels(y_true, *probs.shape)
        logits = _log_probabilities(probs)
        self._log(
            2, f"fitting on {probs.shape[0]} samples, {probs.shape[1]} classes"
        )

        def loss(temperature):
            return _negative_log_likelihood(logits / temperature, labels)

        temperature, before, after = _fit_temperature(loss)
        _store_class_statistics(self, probs, labels)
        self.temperature_ = temperature
        self._log(1, f"fitted temperature T={self.temperature_:.4g}")
        if self.verbose >= 2:
            self._log(2, f"NLL: {before:.4g} -> {after:.4g}")
        return self

    def predict(self, y_pred):
        self._check_fitted()
        probs = to_prob_matrix(y_pred, "y_pred", n_classes=self.prob_mean_.size)
        logits = _log_probabilities(probs)
        # axis=1: scipy's softmax defaults to summing over ALL axes
        return softmax(logits / self.temperature_, axis=1)


def _negative_log_likelihood(logits: np.ndarray, labels: np.ndarray) -> float:
    """Mean negative log-likelihood of the true classes.

    ``-mean(log p_true)`` with the probabilities from
    :func:`scipy.special.log_softmax` — the numerically stable softmax.
    """
    rows = np.arange(labels.size)
    return float(-np.mean(log_softmax(logits, axis=1)[rows, labels]))
