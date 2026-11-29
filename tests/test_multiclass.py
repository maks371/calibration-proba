"""Tests for the multiclass calibrators."""

import warnings

import numpy as np
import pytest
from scipy.special import log_softmax as scipy_log_softmax
from scipy.special import softmax as scipy_softmax

from calibration_proba import (
    IsotonicLinearCalibrator,
    SharedIsotonicLinearCalibrator,
    SharedSigmoidCalibrator,
    SigmoidCalibrator,
    TemperatureScalingCalibrator,
)
from calibration_proba._calibrators.multiclass.temperature import _negative_log_likelihood
from calibration_proba.base import NotFittedError, _LOG_EPS


def _softmax(logits):
    shifted = logits - logits.max(axis=1, keepdims=True)
    exponentials = np.exp(shifted)
    return exponentials / exponentials.sum(axis=1, keepdims=True)


def _nll(probs, labels):
    return -float(np.mean(np.log(probs[np.arange(labels.size), labels])))


def _assert_raises(exception_type, func, *args, **kwargs):
    try:
        func(*args, **kwargs)
    except exception_type:
        return
    raise AssertionError(f"expected {exception_type.__name__} to be raised")


def _multiclass_sample(n, n_classes, temperature, rng):
    logits = rng.normal(size=(n, n_classes))
    true_probs = _softmax(logits)
    labels = (
        (true_probs.cumsum(axis=1) < rng.uniform(size=(n, 1))).sum(axis=1)
    ).astype(int)
    labels = np.clip(labels, 0, n_classes - 1)
    predictions = _softmax(temperature * logits)
    return predictions, labels, true_probs


# ------------------------------------------------------------ temperature
def test_temperature_scaling_recovers_temperature():
    rng = np.random.default_rng(0)
    predictions, labels, _ = _multiclass_sample(30_000, 4, 2.0, rng)

    calib = TemperatureScalingCalibrator().fit(predictions, labels)

    assert 1.7 < calib.temperature_ < 2.3


def test_temperature_scaling_reduces_log_loss():
    rng = np.random.default_rng(1)
    predictions, labels, _ = _multiclass_sample(20_000, 5, 2.5, rng)

    calib = TemperatureScalingCalibrator().fit(predictions, labels)
    calibrated = calib.predict(predictions)

    assert _nll(calibrated, labels) < _nll(predictions, labels)
    assert np.allclose(calibrated.sum(axis=1), 1.0)


def test_temperature_scaling_accepts_one_hot_targets():
    rng = np.random.default_rng(2)
    predictions, labels, _ = _multiclass_sample(3_000, 3, 1.5, rng)
    one_hot = np.eye(3)[labels]

    from_labels = TemperatureScalingCalibrator().fit(predictions, labels)
    from_one_hot = TemperatureScalingCalibrator().fit(predictions, one_hot)
    from_column = TemperatureScalingCalibrator().fit(predictions, labels[:, None])

    assert from_labels.temperature_ == from_one_hot.temperature_
    assert from_labels.temperature_ == from_column.temperature_


def test_temperature_boundary_saturation_warns():
    rng = np.random.default_rng(7)
    predictions, _, _ = _multiclass_sample(2_000, 3, 2.0, rng)
    labels = rng.integers(0, 3, size=2_000)  # unrelated to the predictions

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        TemperatureScalingCalibrator().fit(predictions, labels)

    assert any(
        issubclass(entry.category, RuntimeWarning) and "boundary" in str(entry.message)
        for entry in caught
    )


def test_temperature_stays_at_one_for_nearly_uniform_scores():
    labels = np.arange(3)
    predictions = np.full((3, 3), 1.0 / 3.0)
    predictions[labels, labels] -= 1e-7
    predictions[labels, (labels + 1) % 3] += 1e-7
    at_upper_bound = scipy_softmax(np.log(predictions) / 100.0, axis=1)
    gain = _nll(predictions, labels) - _nll(at_upper_bound, labels)
    assert 0.0 < gain <= 1e-6

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        calib = TemperatureScalingCalibrator().fit(predictions, labels)

    assert calib.temperature_ == 1.0
    assert not caught


def test_temperature_interior_optimum_does_not_warn():
    rng = np.random.default_rng(8)
    predictions, labels, _ = _multiclass_sample(2_000, 3, 2.0, rng)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        TemperatureScalingCalibrator().fit(predictions, labels)

    assert not any(
        issubclass(entry.category, RuntimeWarning) and "boundary" in str(entry.message)
        for entry in caught
    )


def test_temperature_interrupted_refit_preserves_fitted_state():
    probs = np.full((3, 3), 1.0 / 3.0)
    fitted = TemperatureScalingCalibrator().fit(probs, [0, 1, 2])
    expected = fitted.predict(probs)
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        with pytest.raises(RuntimeWarning, match="search boundary"):
            fitted.fit([[0.51, 0.49], [0.49, 0.51]], [0, 1])

    assert fitted.temperature_ == 1.0
    np.testing.assert_array_equal(fitted.predict(probs), expected)


# ------------------------------------------------------------- shared pools
def test_shared_sigmoid_matches_pooled_binary_fit():
    rng = np.random.default_rng(3)
    predictions, labels, _ = _multiclass_sample(3_000, 4, 2.0, rng)

    calib = SharedSigmoidCalibrator().fit(predictions, labels)

    pooled_targets = np.eye(4)[labels].ravel()
    direct = SigmoidCalibrator(calibrate_logits=False).fit(predictions.ravel(), pooled_targets)
    assert direct.coef_ > 0.0
    assert calib.calibrator_.coef_ == direct.coef_
    assert calib.calibrator_.intercept_ == direct.intercept_


@pytest.mark.parametrize("smooth_targets", [True, False])
def test_shared_sigmoid_uses_zero_slope_for_reversed_class_ranking(smooth_targets):
    predictions = np.array([
        [0.1, 0.6, 0.3],
        [0.3, 0.1, 0.6],
        [0.6, 0.3, 0.1],
    ])
    labels = np.arange(3)
    pooled_targets = np.eye(3)[labels].ravel()
    direct = SigmoidCalibrator(smooth_targets=smooth_targets, calibrate_logits=False).fit(
        predictions.ravel(), pooled_targets
    )
    assert direct.coef_ < 0.0

    calib = SharedSigmoidCalibrator(smooth_targets=smooth_targets).fit(predictions, labels)

    assert calib.calibrator_.coef_ == 0.0
    base_rate = (3 * (4 / 5) + 6 * (1 / 8)) / 9 if smooth_targets else 1 / 3
    assert calib.calibrator_.intercept_ == pytest.approx(np.log(base_rate / (1 - base_rate)))
    np.testing.assert_allclose(calib.predict(predictions), np.full((3, 3), 1 / 3))


def test_shared_isotonic_linear_matches_pooled_binary_fit():
    rng = np.random.default_rng(4)
    predictions, labels, _ = _multiclass_sample(3_000, 3, 2.0, rng)

    calib = SharedIsotonicLinearCalibrator(max_bins=5).fit(predictions, labels)

    pooled_targets = np.eye(3)[labels].ravel()
    direct = IsotonicLinearCalibrator(max_bins=5).fit(
        predictions.ravel(), pooled_targets
    )
    assert np.allclose(calib.calibrator_.bin_edges_, direct.bin_edges_)
    assert np.allclose(calib.calibrator_.bin_slopes_, direct.bin_slopes_)
    assert np.allclose(
        calib.calibrator_.bin_intercepts_, direct.bin_intercepts_
    )


def test_shared_methods_output_is_proper_distribution():
    rng = np.random.default_rng(5)
    predictions, labels, _ = _multiclass_sample(2_000, 5, 2.0, rng)

    for calib in (
        SharedSigmoidCalibrator(),
        SharedIsotonicLinearCalibrator(max_bins=6),
    ):
        calibrated = calib.fit(predictions, labels).predict(predictions)
        assert calibrated.shape == predictions.shape
        assert np.all(calibrated >= 0.0)
        assert np.allclose(calibrated.sum(axis=1), 1.0)


def test_shared_isotonic_linear_reduces_log_loss():
    rng = np.random.default_rng(6)
    predictions, labels, _ = _multiclass_sample(20_000, 4, 2.5, rng)

    calib = SharedIsotonicLinearCalibrator().fit(predictions, labels)

    assert _nll(calib.predict(predictions), labels) < _nll(predictions, labels)


def test_shared_sigmoid_reduces_log_loss():
    rng = np.random.default_rng(9)
    predictions, labels, _ = _multiclass_sample(20_000, 4, 2.5, rng)

    calib = SharedSigmoidCalibrator().fit(predictions, labels)

    assert _nll(calib.predict(predictions), labels) < _nll(predictions, labels)


def test_shared_zero_row_falls_back_to_uniform():
    rng = np.random.default_rng(10)
    predictions, labels, _ = _multiclass_sample(500, 3, 1.5, rng)

    calib = SharedIsotonicLinearCalibrator().fit(predictions, labels)
    # a mapping that sends every score to zero leaves all rows depleted
    inner = calib.calibrator_
    inner.bin_slopes_ = np.zeros_like(inner.bin_slopes_)
    inner.bin_intercepts_ = np.zeros_like(inner.bin_intercepts_)

    calibrated = calib.predict(predictions)

    assert np.allclose(calibrated, 1.0 / 3.0)


def test_shared_accepts_one_hot_targets():
    rng = np.random.default_rng(11)
    predictions, labels, _ = _multiclass_sample(2_000, 3, 1.5, rng)
    one_hot = np.eye(3)[labels]

    from_labels = SharedSigmoidCalibrator().fit(predictions, labels)
    from_one_hot = SharedSigmoidCalibrator().fit(predictions, one_hot)

    assert (
        from_labels.calibrator_.coef_ == from_one_hot.calibrator_.coef_
    )


# -------------------------------------------------------------- validation
def test_predict_before_fit_raises():
    _assert_raises(
        NotFittedError,
        TemperatureScalingCalibrator().predict,
        np.full((5, 3), 1.0 / 3.0),
    )


@pytest.mark.parametrize("calibrator_cls", [
    TemperatureScalingCalibrator,
    SharedSigmoidCalibrator,
    SharedIsotonicLinearCalibrator,
])
@pytest.mark.parametrize(("labels", "message"), [
    ([], "same number of samples"),
    ([0], "same number of samples"),
    ([0, 1, 2], "same number of samples"),
    ([0, 3], "must be within"),
    ([0, 1.000009], "integer class labels"),
    ([[0, 1]], "got shape"),
    ([[1, 0, 0], [0, 0, 0]], "one-hot rows"),
    ([[1, 0, 0], [0, 1, 1]], "one-hot rows"),
    ([[1, 0, 0], [0.5, 0.5, 0]], "one-hot rows"),
    ([[1, 0, 0], [np.nan, 0, 0]], "finite values"),
])
def test_invalid_labels_raise(calibrator_cls, labels, message):
    predictions = np.full((2, 3), 1.0 / 3.0)

    with pytest.raises(ValueError, match=message):
        calibrator_cls().fit(predictions, labels)


@pytest.mark.parametrize("calibrator_cls", [
    TemperatureScalingCalibrator,
    SharedSigmoidCalibrator,
    SharedIsotonicLinearCalibrator,
])
def test_predict_rejects_wrong_number_of_classes(calibrator_cls):
    rng = np.random.default_rng(6)
    predictions, labels, _ = _multiclass_sample(500, 3, 2.0, rng)
    calib = calibrator_cls().fit(predictions, labels)

    for n_classes in [2, 4]:
        with pytest.raises(ValueError, match="must have 3 class columns"):
            calib.predict(np.full((1, n_classes), 1.0 / n_classes))


def test_temperature_predict_is_scipy_softmax():
    """The prediction delegates to scipy.special.softmax, axis=1: the same
    expression the calibrator applies, evaluated with scipy directly."""
    rng = np.random.default_rng(40)
    logits = rng.normal(scale=2.0, size=(2000, 4))
    # labels drawn from the TRUE distribution softmax(logits); the model is
    # the same distribution sharpened 3x — overconfident
    true_probs = scipy_softmax(logits, axis=1)
    labels = (rng.uniform(size=(2000, 1)) > true_probs.cumsum(axis=1)).sum(axis=1)
    overconfident = scipy_softmax(3.0 * logits, axis=1)
    calib = TemperatureScalingCalibrator().fit(overconfident, labels)

    calibrated = calib.predict(overconfident)
    expected = scipy_softmax(
        np.log(np.clip(overconfident, _LOG_EPS, None)) / calib.temperature_,
        axis=1,
    )

    assert np.array_equal(calibrated, expected)
    assert np.allclose(calibrated.sum(axis=1), 1.0)
    assert calib.temperature_ > 1.0          # overconfident -> softened


def test_negative_log_likelihood_is_log_softmax_of_the_true_class():
    rng = np.random.default_rng(41)
    logits = rng.normal(scale=300.0, size=(300, 5))   # extreme values included
    labels = rng.integers(0, 5, size=300)

    value = _negative_log_likelihood(logits, labels)

    assert value == float(
        -np.mean(scipy_log_softmax(logits, axis=1)[np.arange(labels.size), labels])
    )
