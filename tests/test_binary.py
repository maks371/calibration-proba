"""Tests for the binary calibrators."""

import warnings
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.optimize import LinearConstraint
from scipy.special import expit as scipy_expit
from scipy.special import logit as scipy_logit

from calibration_proba import (
    BinaryTemperatureScalingCalibrator,
    IsotonicCalibrator,
    IsotonicLinearCalibrator,
    SigmoidCalibrator,
    TemperatureScalingCalibrator,
)
from calibration_proba._calibrators.binary import isotonic_linear, sigmoid
from calibration_proba.base import NotFittedError, calibration_bins, crowded_window


def _sigmoid(values):
    return 1.0 / (1.0 + np.exp(-values))


def _band_array(scores):
    """The zoom-inset band as the calibrators store it."""
    band = crowded_window(scores)
    return np.array([np.nan, np.nan]) if band is None else np.asarray(band, dtype=float)


def _assert_raises(exception_type, func, *args, **kwargs):
    try:
        func(*args, **kwargs)
    except exception_type:
        return
    raise AssertionError(f"expected {exception_type.__name__} to be raised")


def _binary_sample(n, true_prob_fn, rng):
    scores = rng.uniform(0.0, 1.0, size=n)
    targets = rng.binomial(1, np.clip(true_prob_fn(scores), 0.0, 1.0))
    return scores.astype(float), targets.astype(float)


# -------------------------------------------------------- isotonic linear
def test_isotonic_linear_preserves_bin_means():
    rng = np.random.default_rng(0)
    scores, targets = _binary_sample(40_000, lambda s: 0.05 + 0.9 * s**2, rng)

    calib = IsotonicLinearCalibrator(max_bins=10).fit(scores, targets)
    calibrated = calib.predict(scores)

    bin_ids = np.searchsorted(calib.bin_edges_, scores, side="right")
    for bin_id in np.unique(bin_ids):
        mask = bin_ids == bin_id
        assert abs(calibrated[mask].mean() - targets[mask].mean()) < 0.03


def test_isotonic_linear_is_monotone_and_bounded():
    rng = np.random.default_rng(1)
    scores, targets = _binary_sample(20_000, lambda s: 0.2 + 0.6 * s, rng)

    calibrated = IsotonicLinearCalibrator().fit(scores, targets).predict(scores)

    assert np.all((calibrated >= 0.0) & (calibrated <= 1.0))
    order = np.argsort(scores)
    assert np.all(np.diff(calibrated[order]) >= -1e-9)


def test_isotonic_linear_handles_duplicate_scores():
    rng = np.random.default_rng(2)
    scores = rng.integers(0, 4, size=10_000) / 3.0
    targets = rng.binomial(1, scores).astype(float)

    calib = IsotonicLinearCalibrator()
    calibrated = calib.fit(scores, targets).predict(scores)

    assert calibrated.shape == scores.shape
    assert np.all((calibrated >= 0.0) & (calibrated <= 1.0))


def test_isotonic_linear_single_bin():
    rng = np.random.default_rng(3)
    scores = np.full(500, 0.42)
    targets = rng.binomial(1, 0.42, size=500).astype(float)

    calibrated = IsotonicLinearCalibrator().fit(scores, targets).predict(scores)

    assert abs(calibrated.mean() - targets.mean()) < 1e-9


@pytest.mark.parametrize("beta", [0.0, 0.6])
def test_isotonic_linear_single_bin_rejects_nonfinite_slope(beta):
    scores = [0.0, 1e-310]
    calib = IsotonicLinearCalibrator(max_bins=1, beta=beta)

    with pytest.warns(RuntimeWarning, match="single-block slope solution"):
        calib.fit(scores, [0, 1])

    np.testing.assert_array_equal(calib.bin_slopes_, [0.0])
    np.testing.assert_array_equal(calib.predict(scores), [0.5, 0.5])


def test_isotonic_linear_max_bins_caps_blocks():
    rng = np.random.default_rng(4)
    scores, targets = _binary_sample(10_000, lambda s: 0.1 + 0.8 * s, rng)

    for max_bins in (3, 5):
        calib = IsotonicLinearCalibrator(max_bins=max_bins).fit(scores, targets)
        assert calib.bin_edges_.size + 1 <= max_bins


def test_isotonic_linear_invalid_parameters_raise():
    _assert_raises(ValueError, IsotonicLinearCalibrator, max_bins=0)
    _assert_raises(ValueError, IsotonicLinearCalibrator, merge_rule="closest")
    _assert_raises(ValueError, IsotonicLinearCalibrator, alpha=-0.1)
    _assert_raises(ValueError, IsotonicLinearCalibrator, beta=-0.5)
    _assert_raises(ValueError, IsotonicLinearCalibrator, alpha=0.0, beta=0.0)


def test_isotonic_linear_elastic_net_paths():
    rng = np.random.default_rng(14)
    scores, targets = _binary_sample(8_000, lambda s: 0.1 + 0.8 * s, rng)

    # elastic net (default), pure L2 and pure L1 must all produce a valid
    # monotone bounded mapping on a dense grid over the training range
    grid = np.linspace(scores.min(), scores.max(), 2_001)
    for alpha, beta in ((0.4, 0.6), (0.0, 1.0), (1.0, 0.0)):
        calib = IsotonicLinearCalibrator(alpha=alpha, beta=beta).fit(scores, targets)
        calibrated = calib.predict(grid)
        assert np.all((calibrated >= 0.0) & (calibrated <= 1.0))
        assert np.all(np.diff(calibrated) >= -1e-9)


@pytest.mark.parametrize(("alpha", "beta"), [(0.4, 0.6), (1.0, 0.0)])
def test_isotonic_linear_joins_three_bins_at_switch_points(alpha, beta):
    scores = np.repeat([0.0, 0.1, 0.3, 0.5, 0.6, 0.8], 10)
    positive_counts = np.array([0, 0, 3, 3, 9, 9])
    targets = (np.arange(10) < positive_counts[:, None]).ravel()
    calib = IsotonicLinearCalibrator(max_bins=3, alpha=alpha, beta=beta)

    calib.fit(scores, targets)

    edges = calib.bin_edges_
    np.testing.assert_array_equal(edges, [0.3, 0.6])
    assert calib.bin_slopes_[0] == 0.0
    assert np.all(calib.bin_slopes_[1:] >= 1e-8)
    assert np.all(np.diff(calib.predict([0.3, 0.5, 0.6, 0.8])) > 0.0)
    at_edges = calib.predict(edges)
    np.testing.assert_allclose(
        calib.predict(np.nextafter(edges, -np.inf)), at_edges, atol=1e-9, rtol=0
    )
    np.testing.assert_allclose(at_edges, [0.0, 0.9], atol=1e-9, rtol=0)
    np.testing.assert_allclose(
        calib.predict(scores).reshape(3, -1).mean(axis=1),
        [0.0, 0.3, 0.9], atol=1e-9, rtol=0,
    )


def test_isotonic_linear_gaps_are_non_negative():
    rng = np.random.default_rng(15)
    scores, targets = _binary_sample(8_000, lambda s: 0.05 + 0.9 * s**2, rng)

    calib = IsotonicLinearCalibrator().fit(scores, targets)
    k, b = calib.bin_slopes_, calib.bin_intercepts_
    edges = calib.bin_edges_

    left_limits = k[:-1] * edges + b[:-1]
    right_limits = k[1:] * edges + b[1:]
    gaps = np.concatenate((
        [k[0] * scores.min() + b[0]],
        right_limits - left_limits,
        [1.0 - (k[-1] * scores.max() + b[-1])],
    ))
    assert np.all(gaps >= -1e-9)


def test_isotonic_linear_reduces_only_lower_bounds_in_tight_constraints():
    matrix = np.array([
        [0.1, 0.0, 0.0, 0.0],
        [0.2, 0.1, 0.0, 0.0],
        [0.0, 0.2, 0.1, 0.0],
        [0.0, 0.0, 0.2, 0.1],
        [0.0, 0.0, 0.0, 0.1],
    ])
    q = np.array([0.0, 0.1, 1e-10, 0.5, 0.2])

    lower, upper = isotonic_linear._slope_bounds(matrix, q).T

    assert lower[0] == upper[0] == 0.0
    assert np.all((lower[1:3] > 0.0) & (lower[1:3] < 1e-8))
    assert lower[3] == 1e-8
    assert np.all(matrix @ lower <= q)


@pytest.mark.parametrize("lp_success", [True, False])
def test_isotonic_linear_qp_fallback_keeps_adaptive_bounds(monkeypatch, lp_success):
    received = {}
    linprog = isotonic_linear.linprog

    def fake_slsqp(*args, x0, bounds, **kwargs):
        received["qp"] = bounds
        np.testing.assert_array_equal(x0, bounds[:, 0])
        return SimpleNamespace(success=True, x=np.zeros_like(x0))

    def solve_lp(*args, bounds, **kwargs):
        received["lp"] = bounds
        if lp_success:
            return linprog(*args, bounds=bounds, **kwargs)
        return SimpleNamespace(success=True, x=np.zeros(len(bounds)))

    monkeypatch.setattr(isotonic_linear, "minimize", fake_slsqp)
    monkeypatch.setattr(isotonic_linear, "linprog", solve_lp)
    mean_x = np.array([0.05, 0.4, 0.7])
    mean_y = np.array([0.0, 0.3, 0.9])

    with pytest.warns(RuntimeWarning) as caught:
        slopes = isotonic_linear._solve_gap_slopes(
            np.array([0.0, 0.3, 0.6]), 0.8, mean_x, mean_y, 0.4, 0.6
        )

    np.testing.assert_array_equal(received["lp"], received["qp"])
    assert slopes[0] == 0.0 and np.all(slopes[1:] >= 1e-8)
    assert any("falling back" in str(item.message) for item in caught)
    assert any("linear-program slope solution" in str(item.message) for item in caught) == (
        not lp_success
    )
    if not lp_success:
        np.testing.assert_array_equal(slopes, received["lp"][:, 0])


def test_isotonic_linear_qp_feasibility_threshold(monkeypatch):
    """The SLSQP solution is kept up to a gap violation of 1e-9, not beyond."""
    # two segments switching at 0.5 through their mean points: the
    # constraints read 0.25 k_1 <= 0.25, 0.25 (k_1 + k_2) <= 0.5, 0.25 k_2 <= 0.25,
    # so slopes (1 + 2v, 1 + 2v) violate the middle row by exactly v
    lo = np.array([0.0, 0.5])
    mean_x = np.array([0.25, 0.75])
    mean_y = np.array([0.25, 0.75])

    def solve_with_fake_slsqp(violation):
        def fake_slsqp(*args, constraints, **kwargs):
            assert isinstance(constraints, LinearConstraint)
            np.testing.assert_array_equal(
                constraints.A, [[0.25, 0.0], [0.25, 0.25], [0.0, 0.25]]
            )
            np.testing.assert_array_equal(constraints.lb, [-np.inf] * 3)
            np.testing.assert_array_equal(constraints.ub, [0.25, 0.5, 0.25])
            return SimpleNamespace(success=True, x=np.full(2, 1.0 + 2.0 * violation))

        monkeypatch.setattr(isotonic_linear, "minimize", fake_slsqp)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            slopes = isotonic_linear._solve_gap_slopes(lo, 1.0, mean_x, mean_y, 0.4, 0.6)
        return slopes, [str(w.message) for w in caught]

    # round-off level: accepted as is, no fallback
    slopes, messages = solve_with_fake_slsqp(1e-10)
    assert np.array_equal(slopes, np.full(2, 1.0 + 2e-10))
    assert messages == []

    # beyond the threshold: the L1 fallback replaces the infeasible solution
    slopes, messages = solve_with_fake_slsqp(1e-8)
    assert any("falling back" in message for message in messages)
    assert np.allclose(slopes, np.full(2, 1.0), atol=1e-9)


@pytest.mark.parametrize("beta", [0.0, 0.6])
@pytest.mark.parametrize("lp_slopes", [[np.nan, 0.0], [-0.1, 0.0], [10.0, 0.0]])
def test_isotonic_linear_rejects_invalid_lp_slopes(monkeypatch, beta, lp_slopes):
    def fake_slsqp(*args, **kwargs):
        return SimpleNamespace(success=True, x=np.array([-np.inf, 0.0]))

    def fake_linprog(*args, **kwargs):
        return SimpleNamespace(success=True, x=np.array(lp_slopes))

    monkeypatch.setattr(isotonic_linear, "minimize", fake_slsqp)
    monkeypatch.setattr(isotonic_linear, "linprog", fake_linprog)
    # Each block contains two scores with event rates of 0 and 1 respectively.
    scores = [0.0, 0.25, 0.75, 1.0]
    calib = IsotonicLinearCalibrator(beta=beta)

    with pytest.warns(RuntimeWarning) as caught:
        calib.fit(scores, [0, 0, 1, 1])

    assert any("linear-program slope solution" in str(w.message) for w in caught)
    if beta:
        assert any("falling back" in str(w.message) for w in caught)
    np.testing.assert_array_equal(calib.bin_slopes_, [0.0, 0.0])
    np.testing.assert_array_equal(calib.predict(scores), [0.0, 0.0, 1.0, 1.0])


# ---------------------------------------------------------------- sigmoid
@pytest.mark.parametrize("calibrate_logits", [True, False])
def test_sigmoid_recovers_parameters(calibrate_logits):
    rng = np.random.default_rng(5)
    scores = rng.uniform(size=30_000)
    targets = rng.binomial(1, _sigmoid(1.8 * scores - 0.7)).astype(float)

    probabilities = scipy_expit(scores) if calibrate_logits else scores
    calib = SigmoidCalibrator(calibrate_logits=calibrate_logits).fit(probabilities, targets)

    assert abs(calib.coef_ - 1.8) < 0.1
    assert abs(calib.intercept_ + 0.7) < 0.1


@pytest.mark.parametrize("smooth_targets", [True, False])
def test_sigmoid_single_class_matches_fitted_target(smooth_targets):
    rng = np.random.default_rng(16)
    scores = rng.uniform(size=500)

    for label in (0.0, 1.0):
        calib = SigmoidCalibrator(smooth_targets=smooth_targets).fit(
            scores, np.full(500, label)
        )
        expected = (500 * label + 1) / 502 if smooth_targets else label

        assert calib.coef_ == 0.0
        np.testing.assert_allclose(calib.predict(scores), expected, atol=1e-8)


def test_sigmoid_default_preserves_platt_target_mean_with_l2():
    scores = np.linspace(0.0, 1.0, 10)
    labels = np.array([0] * 9 + [1])
    default = SigmoidCalibrator().fit(scores, labels)
    hard = SigmoidCalibrator(smooth_targets=False).fit(scores, labels)

    assert default.smooth_targets is True
    assert default.calibrate_logits is True
    assert default.l2 == hard.l2 == 1e-6
    np.testing.assert_allclose(
        default.predict(scores).mean(), (9 / 11 + 2 / 3) / 10, atol=1e-9, rtol=0
    )
    np.testing.assert_allclose(hard.predict(scores).mean(), labels.mean(), atol=1e-9, rtol=0)


def test_sigmoid_platt_targets_give_finite_unpenalized_fit_on_separable_data():
    scores = np.repeat([0.1, 0.9], [12, 4])
    labels = np.repeat([0, 1], [12, 4])
    calib = SigmoidCalibrator(l2=0).fit(scores, labels)

    np.testing.assert_allclose(calib.predict([0.1, 0.9]), [1 / 14, 5 / 6], atol=1e-8)


def test_sigmoid_l2_leaves_ordinary_fits_practically_unchanged():
    rng = np.random.default_rng(20)
    scores = rng.uniform(size=30_000)
    targets = rng.binomial(1, _sigmoid(1.8 * scores - 0.7)).astype(float)

    unpenalized = SigmoidCalibrator(l2=0.0).fit(scores, targets)
    default = SigmoidCalibrator().fit(scores, targets)

    assert default.l2 == 1e-6
    assert abs(default.coef_ - unpenalized.coef_) / abs(unpenalized.coef_) < 0.01
    assert abs(default.intercept_ - unpenalized.intercept_) < 0.01


def test_sigmoid_l2_bounds_the_slope_on_separable_data():
    rng = np.random.default_rng(7)
    scores = rng.uniform(size=200)
    targets = (scores > 0.5).astype(float)

    slopes = [
        abs(SigmoidCalibrator(l2=l2, smooth_targets=False).fit(scores, targets).coef_)
        for l2 in (0.0, 1e-6, 1e-4)
    ]
    calibrated = SigmoidCalibrator(l2=1e-6, smooth_targets=False).fit(
        scores, targets
    ).predict(scores)

    assert slopes[0] > slopes[1] * 5.0          # unpenalized: the slope runs away
    assert slopes[1] < 500.0                    # the default keeps it bounded
    assert slopes[2] < slopes[1]                # a stronger penalty bounds it harder
    assert np.all((calibrated >= 0.0) & (calibrated <= 1.0))


@pytest.mark.parametrize("calibrate_logits", [True, False])
def test_sigmoid_predict_is_scipy_expit(calibrate_logits):
    """Prediction uses the selected score scale, including at 0 and 1."""
    rng = np.random.default_rng(42)
    scores = np.concatenate((rng.uniform(size=2_000), [0.0, 1.0]))
    calib = SigmoidCalibrator(l2=0.0, calibrate_logits=calibrate_logits).fit(
        scores, rng.binomial(1, scores).astype(float)
    )

    predicted = calib.predict(scores)

    predictors = scores
    if calibrate_logits:
        class_logs = np.log(np.maximum(np.column_stack([1 - scores, scores]), 1e-12))
        predictors = class_logs[:, 1] - class_logs[:, 0]
    np.testing.assert_array_equal(
        predicted, scipy_expit(calib.coef_ * predictors + calib.intercept_)
    )
    assert np.all((predicted >= 0.0) & (predicted <= 1.0))


def test_sigmoid_loss_preserves_derivatives_at_saturated_margins():
    scores = np.array([0.0, 1.0])
    targets = np.array([0.0, 1.0])
    theta = np.array([80.0, -40.0])
    loss = sigmoid._LogisticLoss(scores, targets)
    tail = np.exp(-40.0)

    np.testing.assert_allclose(loss.loss(theta), np.log1p(tail), atol=0)
    np.testing.assert_allclose(loss.gradient(theta), [-tail / 2, 0.0], atol=0)
    np.testing.assert_allclose(
        loss.hessian(theta),
        [[tail / 2, tail / 2], [tail / 2, tail]],
        atol=0,
    )


def test_sigmoid_retry_recovers_fit_on_narrow_scores():
    scores = np.linspace(0.0, 1.0, 6)
    targets = [0, 0, 1, 0, 1, 1]
    reference = SigmoidCalibrator(l2=0, calibrate_logits=False).fit(scores, targets)
    narrow_scores = 0.5 + (scores - 0.5) * 1e-6
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        fitted = SigmoidCalibrator(l2=0, calibrate_logits=False).fit(narrow_scores, targets)

    np.testing.assert_allclose(
        fitted.predict(narrow_scores), reference.predict(scores), atol=1e-4, rtol=0
    )


def test_sigmoid_failed_retry_warns_with_solver_reason(monkeypatch):
    calls = []

    def fake_minimize(objective, initial, *, options, **kwargs):
        calls.append((options, objective(np.array([2.0, -1.0]))))
        if len(calls) == 1:
            return SimpleNamespace(
                x=np.array([1.0, -0.5]), nit=200, success=False, message="iteration limit"
            )
        np.testing.assert_array_equal(initial, [1.0, -0.5])
        return SimpleNamespace(
            x=np.array([2.0, -1.0]), nit=7, success=False, message="no improvement"
        )

    monkeypatch.setattr(sigmoid, "minimize", fake_minimize)
    with pytest.warns(RuntimeWarning, match="207 iterations.*no improvement"):
        fitted = SigmoidCalibrator(l2=0.25).fit([0.1, 0.9], [0, 1])

    assert len(calls) == 2
    assert calls[1][0]["max_trust_radius"] > 1000
    assert calls[1][1] == calls[0][1]
    assert fitted.l2 == 0.25


def test_sigmoid_invalid_l2_raises():
    _assert_raises(ValueError, SigmoidCalibrator, l2=-1e-6)
    _assert_raises(ValueError, SigmoidCalibrator, l2=np.nan)
    _assert_raises(ValueError, SigmoidCalibrator, l2=np.inf)


def test_sigmoid_invalid_smoothing_flag_raises():
    with pytest.raises(ValueError, match="smooth_targets"):
        SigmoidCalibrator(smooth_targets="yes")


def test_sigmoid_invalid_logit_flag_raises():
    with pytest.raises(ValueError, match="calibrate_logits"):
        SigmoidCalibrator(calibrate_logits="yes")


# ------------------------------------------------------------ temperature
def test_binary_temperature_matches_two_class_softmax():
    scores = np.repeat(scipy_expit(2.0 * scipy_logit([0.2, 0.8])), 100)
    targets = np.repeat([0, 1, 0, 1], [80, 20, 20, 80])
    binary = BinaryTemperatureScalingCalibrator().fit(scores, targets)
    multiclass = TemperatureScalingCalibrator().fit(np.column_stack((1 - scores, scores)), targets)

    assert binary.temperature_ == pytest.approx(2.0)
    assert binary.temperature_ == pytest.approx(multiclass.temperature_)
    probabilities = np.array([0.0, 1e-14, 0.05, 0.5, 0.8, 1 - 1e-14, 1.0])
    expected = multiclass.predict(np.column_stack((1 - probabilities, probabilities)))[:, 1]
    np.testing.assert_allclose(binary.predict(probabilities), expected, rtol=1e-6)


def test_binary_temperature_keeps_one_for_nearly_uniform_scores():
    scores = [0.5000001, 0.4999999]
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        calibrator = BinaryTemperatureScalingCalibrator().fit(scores, [0, 1])

    assert calibrator.temperature_ == 1.0


# --------------------------------------------------------------- isotonic
def test_isotonic_recovers_monotone_curve():
    rng = np.random.default_rng(6)
    scores, targets = _binary_sample(40_000, lambda s: s**2, rng)

    calib = IsotonicCalibrator().fit(scores, targets)

    for point in (0.3, 0.5, 0.7):
        assert abs(calib.predict(np.array([point]))[0] - point**2) < 0.05


def test_isotonic_max_bins_limits_blocks():
    rng = np.random.default_rng(10)
    scores, targets = _binary_sample(20_000, lambda s: 0.1 + 0.8 * s, rng)

    full = IsotonicCalibrator().fit(scores, targets)
    assert np.unique(full.y_thresholds_).size > 6  # unrestricted fit is rich

    for rule in ("ward", "count"):
        calib = IsotonicCalibrator(max_bins=5, merge_rule=rule).fit(scores, targets)
        calibrated = calib.predict(scores)

        assert np.unique(calib.y_thresholds_).size <= 5
        assert np.all((calibrated >= 0.0) & (calibrated <= 1.0))
        order = np.argsort(scores)
        assert np.all(np.diff(calibrated[order]) >= -1e-12)


def test_isotonic_max_bins_noop_when_fewer_blocks():
    rng = np.random.default_rng(11)
    scores = rng.integers(0, 3, size=5_000) / 2.0  # three unique scores only
    targets = rng.binomial(1, 0.25 * (scores + 1.0)).astype(float)

    plain = IsotonicCalibrator().fit(scores, targets)
    limited = IsotonicCalibrator(max_bins=10, merge_rule="count").fit(scores, targets)

    assert np.array_equal(plain.y_thresholds_, limited.y_thresholds_)


def test_isotonic_max_bins_one_gives_base_rate():
    rng = np.random.default_rng(12)
    scores, targets = _binary_sample(2_000, lambda s: 0.3 + 0.4 * s, rng)

    calib = IsotonicCalibrator(max_bins=1).fit(scores, targets)

    assert np.allclose(calib.y_thresholds_, targets.mean(), atol=1e-9)


def test_isotonic_ward_not_worse_than_count():
    rng = np.random.default_rng(13)
    scores, targets = _binary_sample(10_000, lambda s: 0.05 + 0.9 * s**2, rng)

    errors = {}
    for rule in ("ward", "count"):
        calib = IsotonicCalibrator(max_bins=6, merge_rule=rule).fit(scores, targets)
        errors[rule] = float(np.sum((calib.predict(scores) - targets) ** 2))

    assert errors["ward"] <= errors["count"]


def test_isotonic_max_bins_counts_distinct_levels():
    """Equal-valued neighbours are one block: three levels fill max_bins=3."""
    # rate 0 on five scores, 1/2, then rate 1 on five scores
    scores = np.repeat(np.linspace(0.0, 1.0, 11), [1, 1, 1, 1, 1, 2, 1, 1, 1, 1, 1])
    targets = np.array([0, 0, 0, 0, 0, 1, 0, 1, 1, 1, 1, 1], dtype=float)
    expected = np.array([0, 0, 0, 0, 0, 0.5, 1, 1, 1, 1, 1], dtype=float)

    for rule in ("ward", "count"):
        calib = IsotonicCalibrator(max_bins=3, merge_rule=rule).fit(scores, targets)
        assert np.allclose(calib.y_thresholds_, expected)


# ------------------------------------------- one sort for the whole fit
def test_isotonic_linear_bins_are_the_blocks_of_the_isotonic_fit():
    """The piecewise-linear mapping takes its bins from the same isotonic fit
    that IsotonicCalibrator produces, for both merge rules."""
    rng = np.random.default_rng(17)
    scores = rng.uniform(size=4000)
    targets = rng.binomial(1, 0.1 + 0.8 * scores ** 2).astype(float)

    for max_bins in (3, 10, None):
        for rule in ("ward", "count"):
            step = IsotonicCalibrator(max_bins=max_bins, merge_rule=rule)
            step.fit(scores, targets)
            linear = IsotonicLinearCalibrator(max_bins=max_bins, merge_rule=rule)
            linear.fit(scores, targets)
            block_starts = np.flatnonzero(np.diff(step.y_thresholds_)) + 1

            assert np.array_equal(
                linear.bin_edges_, step.X_thresholds_[block_starts]
            )
            assert linear.bin_slopes_.size == block_starts.size + 1


def test_isotonic_methods_pool_custom_bins_and_keep_prediction_rules():
    scores = np.array([0.11, 0.195, 0.2, 0.21, 0.25, 0.31, 0.32, 0.32, 0.38, 0.65, 0.72, 0.8])
    targets = np.array([0, 0, 0, 1, 1, 0, 0, 0, 0, 0, 1, 1])
    # The cut at 0.2 includes ties on its left. The (0.4, 0.6] bin is empty.
    bins = [0.1, 0.2, 0.3, 0.4, 0.6, 0.8]
    step = IsotonicCalibrator(bins=bins, max_bins=1).fit(scores[::-1], targets[::-1])
    linear = IsotonicLinearCalibrator(bins=bins, max_bins=1).fit(scores, targets)

    np.testing.assert_array_equal(step.X_thresholds_, np.unique(scores))
    np.testing.assert_allclose(
        step.predict(scores), np.repeat([0, 1 / 3, 2 / 3], [3, 6, 3]),
    )
    np.testing.assert_allclose(step.predict([0, 0.205, 0.515, 1]), [0, 1 / 6, 0.5, 2 / 3])
    np.testing.assert_array_equal(linear.bin_edges_, [0.21, 0.65])
    predictions = linear.predict(scores)
    np.testing.assert_allclose(
        [predictions[:3].mean(), predictions[3:9].mean(), predictions[9:].mean()],
        [0, 1 / 3, 2 / 3], atol=1e-12,
    )
    assert np.all(np.diff(linear.predict(np.linspace(0, 1, 1000))) >= -1e-12)


@pytest.mark.parametrize("bins, message", [
    ([0], "at least two edges"),
    ([0, 0.5, 0.5, 1], "strictly increasing"),
    ([0, 0.8, 0.2, 1], "strictly increasing"),
    ([0, np.nan, 1], "finite"),
    ([-0.1, 1], r"\[0, 1\]"),
])
def test_custom_isotonic_bin_edges_are_validated(bins, message):
    for calibrator in (IsotonicCalibrator, IsotonicLinearCalibrator):
        with pytest.raises(ValueError, match=message):
            calibrator(bins=bins)


def test_custom_isotonic_bins_must_cover_training_scores():
    for calibrator in (IsotonicCalibrator, IsotonicLinearCalibrator):
        with pytest.raises(ValueError, match="cover the full range"):
            calibrator(bins=[0.2, 0.8]).fit([0.1, 0.9], [0, 1])


def test_fits_store_the_statistics_of_the_raw_training_data():
    """The fits read their plot statistics off the sorted scores; they must
    equal what the raw data gives — on discrete scores with ties too."""
    rng = np.random.default_rng(18)
    cases = {
        "continuous": rng.uniform(size=1500),
        "discrete": np.round(rng.uniform(size=1500), 1),
        "few distinct values": np.repeat(
            [0.05, 0.1, 0.2, 0.3, 0.4, 0.6, 0.7, 0.8, 0.9],
            [30, 30, 40, 60, 90, 110, 70, 40, 30],
        ),
        "single sample": np.array([0.42]),
        "constant scores": np.full(30, 0.42),
    }
    for name, scores in cases.items():
        targets = rng.binomial(1, np.clip(scores, 0.0, 1.0)).astype(float)
        shuffle = rng.permutation(scores.size)   # the raw order a user passes in
        expected_bins = calibration_bins(scores[shuffle], targets[shuffle])
        expected_band = _band_array(scores[shuffle])

        for calibrator in (
            IsotonicCalibrator(), IsotonicLinearCalibrator(), SigmoidCalibrator(),
        ):
            calib = calibrator.fit(scores, targets)

            assert calib.score_min_ == scores.min(), name
            assert calib.score_max_ == scores.max(), name
            assert calib.score_q90_ == np.quantile(scores, 0.90), name
            assert np.array_equal(
                calib.score_zoom_band_, expected_band, equal_nan=True
            ), name
            assert np.array_equal(
                np.isnan(calib.bin_points_), np.isnan(expected_bins)
            ), name
            assert np.allclose(
                calib.bin_points_, expected_bins, atol=1e-12, equal_nan=True
            ), name


def test_fits_handle_degenerate_scores():
    """One sample, constant scores, two distinct values: every calibrator
    fits, predicts inside [0, 1] and keeps the base rate."""
    rng = np.random.default_rng(19)
    cases = (
        (np.array([0.42]), np.array([1.0])),
        (np.full(300, 0.42), rng.binomial(1, 0.42, 300).astype(float)),
        (
            np.repeat([0.3, 0.7], 150),
            np.concatenate([
                rng.binomial(1, 0.3, 150), rng.binomial(1, 0.7, 150),
            ]).astype(float),
        ),
    )
    for scores, targets in cases:
        for calibrator in (
            IsotonicCalibrator(), IsotonicLinearCalibrator(),
            SigmoidCalibrator(smooth_targets=False),
        ):
            calibrated = calibrator.fit(scores, targets).predict(scores)

            assert calibrated.shape == scores.shape
            assert np.all((calibrated >= 0.0) & (calibrated <= 1.0))
            assert abs(calibrated.mean() - targets.mean()) < 2e-9


def test_isotonic_invalid_parameters_raise():
    _assert_raises(ValueError, IsotonicCalibrator, max_bins=0)
    _assert_raises(ValueError, IsotonicCalibrator, max_bins=2.5)
    _assert_raises(ValueError, IsotonicCalibrator, merge_rule="closest")


def test_isotonic_clips_outside_observed_range():
    rng = np.random.default_rng(7)
    scores, targets = _binary_sample(5_000, lambda s: 0.5 * s + 0.25, rng)

    calib = IsotonicCalibrator().fit(scores, targets)
    calibrated = calib.predict(np.array([0.0, 1.0]))

    assert calibrated[0] == calib.y_thresholds_[0]
    assert calibrated[1] == calib.y_thresholds_[-1]


# -------------------------------------------------------------- validation
def test_predict_before_fit_raises():
    for calibrator in (
        BinaryTemperatureScalingCalibrator(),
        IsotonicLinearCalibrator(),
        SigmoidCalibrator(),
        IsotonicCalibrator(),
    ):
        _assert_raises(NotFittedError, calibrator.predict, np.array([0.5]))


def test_invalid_targets_raise():
    rng = np.random.default_rng(8)
    scores = rng.uniform(size=100)
    targets = rng.uniform(size=100)  # not 0/1

    for calibrator in (
        BinaryTemperatureScalingCalibrator(),
        IsotonicLinearCalibrator(),
        SigmoidCalibrator(),
        IsotonicCalibrator(),
    ):
        _assert_raises(ValueError, calibrator.fit, scores, targets)


def test_length_mismatch_raises():
    _assert_raises(
        ValueError,
        IsotonicLinearCalibrator().fit,
        np.array([0.1, 0.5]),
        np.array([1.0]),
    )
