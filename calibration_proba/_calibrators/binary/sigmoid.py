"""Binary sigmoid calibration and its logistic loss."""

from __future__ import annotations

import warnings

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, log_expit

from ...base import BaseCalibrator, _log_probabilities, check_verbose, to_1d_array
from ._common import _check_pair, _store_score_range


class SigmoidCalibrator(BaseCalibrator):
    """Fit a logistic function to model probabilities in [0, 1].

    The mapping is ``sigmoid(k * x + b)``, where ``x`` is the log odds
    of the input probability by default.

    The coefficients minimize the mean log-loss with a small L2 penalty on
    the slope; the iterations are done by the trust-region Newton method
    ``"trust-exact"`` of :func:`scipy.optimize.minimize`, given the analytic
    gradient and Hessian.

    Parameters
    ----------
    l2 : float, default=1e-6
        Strength of the L2 penalty on the slope: ``0.5 * l2 * k ** 2`` is
        added to the mean log-loss (its strength does not scale with the
        sample size). The intercept is not penalized.
    verbose : {0, 1, 2}, default=0
        Progress reporting: 0 is silent, 1 prints the fitted coefficients,
        2 additionally prints data statistics and the final log-loss.
    smooth_targets : bool, default=True
        Use Platt's smoothed targets: ``(n_pos + 1) / (n_pos + 2)`` for
        positive examples and ``1 / (n_neg + 2)`` for negative examples.
        False fits the original 0/1 labels. With a free intercept the mean
        fitted prediction matches the mean of the targets used in the loss.
    calibrate_logits : bool, default=True
        Use the log odds of the input probabilities in the sigmoid. Both
        class probabilities are floored at 1e-12 before taking logarithms.
        False uses the input probabilities directly.
    """

    _fitted_attrs = ("coef_", "intercept_")

    def __init__(
        self, l2: float = 1e-6, verbose: int = 0, *,
        smooth_targets: bool = True, calibrate_logits: bool = True,
    ):
        l2 = float(l2)
        if not np.isfinite(l2) or l2 < 0.0:
            raise ValueError(
                f"l2 must be a finite non-negative number, got {l2!r}"
            )
        self.l2 = l2
        if not isinstance(smooth_targets, (bool, np.bool_)):
            raise ValueError(f"smooth_targets must be a boolean, got {smooth_targets!r}")
        self.smooth_targets = bool(smooth_targets)
        if not isinstance(calibrate_logits, (bool, np.bool_)):
            raise ValueError(f"calibrate_logits must be a boolean, got {calibrate_logits!r}")
        self.calibrate_logits = bool(calibrate_logits)
        self.verbose = check_verbose(verbose)

    def fit(self, y_pred, y_true):
        return self._fit(y_pred, y_true, nonnegative_slope=False)

    def _fit(self, y_pred, y_true, *, nonnegative_slope):
        scores, targets = _check_pair(y_pred, y_true)
        predictors = self._sigmoid_input(scores)
        fitted_targets = _smooth_sigmoid_targets(targets) if self.smooth_targets else targets
        self._log(
            2,
            f"fitting on {scores.size} samples, positive rate "
            f"{targets.mean():.4g}",
        )
        coef, intercept = _fit_logistic(
            predictors, fitted_targets, l2=self.l2, nonnegative_slope=nonnegative_slope
        )
        _store_score_range(self, scores, targets)
        self.coef_ = coef
        self.intercept_ = intercept
        self._log(1, f"fitted coef k={coef:.4g}, intercept b={intercept:.4g}")
        self._log(
            2, f"log-loss {_log_loss(predictors, fitted_targets, coef, intercept):.4g}"
        )
        return self

    def predict(self, y_pred):
        self._check_fitted()
        scores = to_1d_array(y_pred, "y_pred")
        return expit(self.coef_ * self._sigmoid_input(scores) + self.intercept_)

    def _sigmoid_input(self, probabilities):
        if self.calibrate_logits:
            return _log_probabilities(probabilities) - _log_probabilities(1.0 - probabilities)
        return probabilities


def _smooth_sigmoid_targets(targets):
    n_pos = int(targets.sum())
    n_neg = targets.size - n_pos
    return np.where(targets == 1, (n_pos + 1) / (n_pos + 2), 1 / (n_neg + 2))


def _log_loss(scores, targets, coef: float, intercept: float) -> float:
    margin = coef * scores + intercept
    return _mean_log_loss(margin, targets)


def _mean_log_loss(margin, targets) -> float:
    """Mean cross-entropy for hard or smoothed targets."""
    return float(
        -(targets * log_expit(margin) + (1.0 - targets) * log_expit(-margin)).mean()
    )


class _LogisticLoss:
    """Mean log-loss of a 1-D logistic model with its gradient and Hessian.

    ``scipy.optimize.minimize`` asks for the three in separate calls. They are
    evaluated lazily and remembered per argument, so together they cost a
    single pass over the data.
    """

    def __init__(self, scores: np.ndarray, targets: np.ndarray):
        self.scores = scores
        self.targets = targets
        self._at = None

    def _evaluate(self, theta):
        theta = np.asarray(theta, dtype=float)
        at = theta.tobytes()
        if at == self._at:
            return
        margin = self.scores * theta[0] + theta[1]
        prob = expit(margin)
        complement = expit(-margin)
        n = self.targets.size
        residual = self.targets * complement - (1.0 - self.targets) * prob
        weight = prob * complement
        weighted_x = np.dot(weight, self.scores)
        self._loss = _mean_log_loss(margin, self.targets)
        self._gradient = -np.array(
            [np.dot(residual, self.scores), residual.sum()]
        ) / n
        self._hessian = np.array([
            [np.dot(weight * self.scores, self.scores), weighted_x],
            [weighted_x, weight.sum()],
        ]) / n
        self._at = at

    def loss(self, theta) -> float:
        self._evaluate(theta)
        return self._loss

    def gradient(self, theta) -> np.ndarray:
        self._evaluate(theta)
        return self._gradient

    def hessian(self, theta) -> np.ndarray:
        self._evaluate(theta)
        return self._hessian


def _fit_logistic(
    scores, targets, max_iter: int = 200, tol: float = 1e-10, l2: float = 0.0,
    *, nonnegative_slope: bool = False,
):
    """Fit a 1-D logistic model by minimizing the mean log-loss.

    ``0.5 * l2 * coef ** 2`` is added to the objective (the intercept is not
    penalized), so a positive ``l2`` keeps the slope finite when no
    maximum-likelihood solution exists. The trust-region Newton method
    ``"trust-exact"`` of :func:`scipy.optimize.minimize` does the iterations,
    started at the base rate with the analytic gradient and Hessian; ``tol``
    is the gradient norm at which the optimization stops. If the solver
    reaches the iteration limit, it retries once with a larger trust region.

    With a non-negative slope constraint, the optimum is at zero if the
    slope derivative at the best constant fit is non-negative.
    """
    base_rate = float(np.clip(targets.mean(), 1e-9, 1.0 - 1e-9))
    start = np.array([0.0, np.log(base_rate / (1.0 - base_rate))])
    if np.ptp(scores) == 0.0 or targets.min() == targets.max():
        # constant scores or a single class: the slope is unidentified,
        # keep the base rate
        return 0.0, float(start[1])

    loss = _LogisticLoss(scores, targets)
    # The intercept is already optimal at slope zero. By convexity, a
    # non-negative slope derivative makes this the constrained minimum.
    if nonnegative_slope and loss.gradient(start)[0] >= 0.0:
        return 0.0, float(start[1])

    penalized_direction = np.array([1.0, 0.0])       # the slope only
    penalized_hessian = np.diag(penalized_direction)

    def solve(initial, **options):
        return minimize(
            lambda theta: loss.loss(theta) + 0.5 * l2 * theta[0] ** 2,
            initial,
            jac=lambda theta: loss.gradient(theta) + l2 * theta[0] * penalized_direction,
            hess=lambda theta: loss.hessian(theta) + l2 * penalized_hessian,
            method="trust-exact",
            options={"gtol": tol, "maxiter": max_iter, **options},
        )

    result = solve(start)
    total_iterations = result.nit
    solution = result.x
    if not result.success and result.nit >= max_iter:
        restart = solution if np.isfinite(solution).all() else start
        result = solve(restart, max_trust_radius=1e7)
        total_iterations += result.nit
        if np.isfinite(result.x).all():
            solution = result.x
    if not result.success:
        warnings.warn(
            f"sigmoid optimization did not converge after {total_iterations} "
            f"iterations. {result.message}",
            RuntimeWarning,
            stacklevel=2,
        )
    if not np.isfinite(solution).all() or (nonnegative_slope and solution[0] <= 0.0):
        return 0.0, float(start[1])
    return float(solution[0]), float(solution[1])
