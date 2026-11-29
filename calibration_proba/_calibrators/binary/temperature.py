"""Temperature scaling for binary probabilities."""

import numpy as np
from scipy.special import expit, log_expit, logit

from ...base import BaseCalibrator, _LOG_EPS, check_verbose, to_1d_array
from .._temperature import _fit_temperature
from ._common import _check_pair, _store_score_range


_MAX_LOGIT = -np.log(_LOG_EPS)


def _probability_logits(scores):
    """Invert the sigmoid and bound the logits at probabilities 0 and 1."""
    return np.clip(logit(scores), -_MAX_LOGIT, _MAX_LOGIT)


class BinaryTemperatureScalingCalibrator(BaseCalibrator):
    """Scale the log odds of positive-class probabilities.

    The input contains one probability per sample. The calibrated
    probability is ``expit(logit(p) / T)``, with logits bounded at
    ``±log(1e12)`` to handle probabilities near 0 and 1.

    The temperature minimizes mean binary log loss over [0.01, 100].
    The fit keeps ``T = 1`` if the improvement is at most 1e-6.

    Parameters
    ----------
    verbose : {0, 1, 2}, default=0
        Progress reporting. Level 1 prints the fitted temperature.
        Level 2 also prints log loss before and after scaling.
    """

    _fitted_attrs = ("temperature_",)

    def __init__(self, verbose: int = 0):
        self.verbose = check_verbose(verbose)

    def fit(self, y_pred, y_true):
        scores, targets = _check_pair(y_pred, y_true)
        signed_logits = (2.0 * targets - 1.0) * _probability_logits(scores)
        self._log(2, f"fitting on {scores.size} samples")

        def loss(temperature):
            return float(-log_expit(signed_logits / temperature).mean())

        temperature, before, after = _fit_temperature(loss)
        _store_score_range(self, scores, targets)
        self.temperature_ = temperature
        self._log(1, f"fitted temperature T={self.temperature_:.4g}")
        if self.verbose >= 2:
            self._log(2, f"NLL: {before:.4g} -> {after:.4g}")
        return self

    def predict(self, y_pred):
        self._check_fitted()
        scores = to_1d_array(y_pred, "y_pred")
        return expit(_probability_logits(scores) / self.temperature_)
