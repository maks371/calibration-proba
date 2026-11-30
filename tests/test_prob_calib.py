"""Tests for the ProbCalib facade class."""

import json

import numpy as np
import pytest

from calibration_proba import (
    BinaryTemperatureScalingCalibrator,
    IsotonicCalibrator,
    IsotonicLinearCalibrator,
    NotFittedError,
    ProbCalib,
    SharedIsotonicLinearCalibrator,
    SharedSigmoidCalibrator,
    SigmoidCalibrator,
    TemperatureScalingCalibrator,
)


def _softmax(logits):
    shifted = logits - logits.max(axis=1, keepdims=True)
    exponentials = np.exp(shifted)
    return exponentials / exponentials.sum(axis=1, keepdims=True)


def _assert_raises(exception_type, func, *args, **kwargs):
    try:
        func(*args, **kwargs)
    except exception_type:
        return
    raise AssertionError(f"expected {exception_type.__name__} to be raised")


def test_default_method_depends_on_task():
    assert ProbCalib().method == "isotonic_linear"
    assert ProbCalib(task="multiclass").method == "temperature_scaling"
    assert ProbCalib(task="binary", method="sigmoid").method == "sigmoid"


def test_binary_facade_matches_direct_sigmoid():
    rng = np.random.default_rng(0)
    scores = rng.uniform(size=5_000)
    targets = rng.binomial(1, scores).astype(float)

    direct = SigmoidCalibrator().fit(scores, targets)
    facade = ProbCalib(task="binary", method="sigmoid").fit(scores, targets)

    assert abs(direct.coef_ - facade.calibrator_.coef_) < 1e-12
    assert np.allclose(direct.predict(scores), facade.predict(scores))


@pytest.mark.parametrize("smooth_targets", [True, False])
@pytest.mark.parametrize("calibrate_logits", [True, False])
def test_sigmoid_parameters_pass_through_the_facade_and_survive_save_load(
    tmp_path, smooth_targets, calibrate_logits
):
    rng = np.random.default_rng(30)
    scores = rng.uniform(size=800)
    targets = rng.binomial(
        1, 1.0 / (1.0 + np.exp(-(2.0 * scores - 1.0)))
    ).astype(float)

    sigmoid_options = {
        "l2": 1e-4, "smooth_targets": smooth_targets, "calibrate_logits": calibrate_logits,
    }
    direct = SigmoidCalibrator(**sigmoid_options).fit(scores, targets)
    facade = ProbCalib(method="sigmoid", **sigmoid_options)
    facade.fit(scores, targets)
    shared = ProbCalib(
        task="multiclass", method="sigmoid", l2=1e-4, smooth_targets=smooth_targets
    ).fit(np.column_stack([1 - scores, scores]), targets.astype(int))

    assert facade.calibrator_.l2 == 1e-4
    assert facade.calibrator_.smooth_targets is smooth_targets
    assert facade.calibrator_.calibrate_logits is calibrate_logits
    assert facade.calibrator_.coef_ == direct.coef_
    assert shared.calibrator_.calibrator_.l2 == 1e-4
    assert shared.calibrator_.calibrator_.smooth_targets is smooth_targets
    assert shared.calibrator_.calibrator_.calibrate_logits is False
    assert "l2=0.0001" in repr(facade)

    path = tmp_path / "model.npz"
    facade.save_model(path)
    loaded = ProbCalib.load_model(path)

    assert loaded.calibrator_.l2 == 1e-4
    assert loaded.smooth_targets is loaded.calibrator_.smooth_targets is smooth_targets
    assert loaded.calibrate_logits is loaded.calibrator_.calibrate_logits is calibrate_logits
    assert np.array_equal(loaded.predict(scores), facade.predict(scores))


def test_fit_uses_current_parameters_and_persists_fitted_parameters(tmp_path):
    scores, labels = [0.0, 0.25, 0.75, 1.0], [0, 0, 1, 1]
    model = ProbCalib(method="sigmoid")
    model.l2 = 0.5
    model.fit(scores, labels)
    assert model.calibrator_.l2 == 0.5

    model.l2 = 2.0
    path = tmp_path / "model.npz"
    model.save_model(path)
    loaded = ProbCalib.load_model(path)
    assert loaded.l2 == loaded.calibrator_.l2 == 0.5
    np.testing.assert_array_equal(loaded.predict(scores), model.predict(scores))

    model.fit(scores, labels)
    assert model.calibrator_.l2 == 2.0


def test_binary_facade_delegates_parameters():
    calib = ProbCalib(
        task="binary", method="isotonic_linear", max_bins=7, merge_rule="count",
        alpha=0.3, beta=0.7,
    )
    template = calib._new_calibrator()
    assert isinstance(template, IsotonicLinearCalibrator)
    assert template.max_bins == 7
    assert template.merge_rule == "count"
    assert template.alpha == 0.3
    assert template.beta == 0.7


def test_binary_facade_default_max_bins():
    calib = ProbCalib(task="binary")  # method defaults to isotonic_linear
    template = calib._new_calibrator()
    assert isinstance(template, IsotonicLinearCalibrator)
    assert template.max_bins is None
    assert IsotonicLinearCalibrator().max_bins is None
    assert template.alpha == 0.4
    assert template.beta == 0.6


def test_binary_facade_delegates_isotonic_parameters():
    calib = ProbCalib(task="binary", method="isotonic", max_bins=7, merge_rule="count")
    template = calib._new_calibrator()
    assert isinstance(template, IsotonicCalibrator)
    assert template.max_bins == 7
    assert template.merge_rule == "count"


@pytest.mark.parametrize("task, method", [
    ("binary", "sigmoid"),
    ("binary", "temperature_scaling"),
    ("multiclass", "isotonic_linear"),
])
def test_custom_bins_require_binary_isotonic_method(task, method):
    with pytest.raises(ValueError, match="bins is supported only for binary isotonic"):
        ProbCalib(task=task, method=method, bins=[0, 1])


def test_multiclass_temperature_scaling():
    rng = np.random.default_rng(2)
    logits = rng.normal(size=(3_000, 3))
    predictions = _softmax(2.0 * logits)
    labels = rng.integers(0, 3, size=3_000)

    calib = ProbCalib(task="multiclass")
    calibrated = calib.fit(predictions, labels).predict(predictions)

    assert isinstance(calib.calibrator_, TemperatureScalingCalibrator)
    assert np.allclose(calibrated.sum(axis=1), 1.0)


def test_binary_temperature_scaling_roundtrip(tmp_path):
    scores = np.array([0.1, 0.2, 0.8, 0.9])
    labels = [0, 1, 0, 1]
    fitted = ProbCalib(task="binary", method="temperature_scaling").fit(scores, labels)
    path = tmp_path / "binary_temperature.npz"
    fitted.save_model(path)
    loaded = ProbCalib.load_model(path)

    assert isinstance(loaded.calibrator_, BinaryTemperatureScalingCalibrator)
    assert loaded.calibrator_.temperature_ == fitted.calibrator_.temperature_
    np.testing.assert_array_equal(loaded.predict(scores), fitted.predict(scores))


def test_multiclass_facade_builds_shared_methods():
    calib = ProbCalib(task="multiclass", method="sigmoid")
    assert isinstance(calib._new_calibrator(), SharedSigmoidCalibrator)

    calib = ProbCalib(
        task="multiclass", method="isotonic_linear", max_bins=6,
        merge_rule="count", alpha=0.3, beta=0.7,
    )
    template = calib._new_calibrator()
    assert isinstance(template, SharedIsotonicLinearCalibrator)
    assert template.max_bins == 6
    assert template.merge_rule == "count"
    assert template.alpha == 0.3
    assert template.beta == 0.7


def test_multiclass_facade_default_max_bins():
    calib = ProbCalib(task="multiclass", method="isotonic_linear")
    template = calib._new_calibrator()
    assert isinstance(template, SharedIsotonicLinearCalibrator)
    assert template.max_bins == 10


def test_multiclass_rejects_unknown_methods():
    _assert_raises(ValueError, ProbCalib, task="multiclass", method="piecewise")
    # the pre-rename name must no longer be accepted anywhere
    _assert_raises(ValueError, ProbCalib, task="binary", method="piecewise_linear")


def test_fit_returns_self():
    rng = np.random.default_rng(3)
    scores = rng.uniform(size=1_000)
    targets = rng.binomial(1, scores).astype(float)

    calib = ProbCalib()
    assert calib.fit(scores, targets) is calib
    assert calib.predict(scores).shape == scores.shape


def test_predict_before_fit_raises():
    _assert_raises(NotFittedError, ProbCalib().predict, np.array([0.5]))


@pytest.mark.parametrize(("task", "method"), [
    ("binary", "sigmoid"),
    ("binary", "isotonic"),
    ("binary", "isotonic_linear"),
    ("binary", "temperature_scaling"),
    ("multiclass", "temperature_scaling"),
    ("multiclass", "sigmoid"),
    ("multiclass", "isotonic_linear"),
])
@pytest.mark.parametrize("invalid_score", [-0.01, np.nextafter(1.0, np.inf), 1e6])
def test_fit_and_predict_require_scores_in_unit_interval(task, method, invalid_score):
    if task == "binary":
        scores = np.array([0.0, 0.25, 0.75, 1.0])
        labels = [0, 1, 0, 1]
    else:
        scores = np.array([[0.0, 1.0], [0.5, 0.5], [0.8, 0.2], [0.2, 0.8]])
        labels = [1, 0, 0, 0]
    invalid = scores.copy()
    invalid.flat[0] = invalid_score
    calib = ProbCalib(task=task, method=method)

    with pytest.raises(ValueError, match=r"y_pred must contain only values in \[0, 1\]"):
        calib.fit(invalid, labels)

    calib.fit(scores, labels)
    assert calib.predict(scores).shape == scores.shape
    with pytest.raises(ValueError, match=r"y_pred must contain only values in \[0, 1\]"):
        calib.predict(invalid)


def test_invalid_task_raises():
    _assert_raises(ValueError, ProbCalib, task="regression")
    _assert_raises(ValueError, ProbCalib, task="multiclass", method="piecewise")


def test_isotonic_facade():
    rng = np.random.default_rng(4)
    scores = rng.uniform(size=2_000)
    targets = rng.binomial(1, scores).astype(float)

    calib = ProbCalib(task="binary", method="isotonic").fit(scores, targets)
    assert isinstance(calib.calibrator_, IsotonicCalibrator)
    calibrated = calib.predict(scores)
    assert np.all((calibrated >= 0.0) & (calibrated <= 1.0))


# ------------------------------------------------------------- persistence
def test_save_before_fit_raises(tmp_path):
    _assert_raises(NotFittedError, ProbCalib().save_model, tmp_path / "m.json")


def test_save_load_roundtrip_isotonic_linear(tmp_path):
    rng = np.random.default_rng(5)
    scores = rng.uniform(size=3_000)
    targets = rng.binomial(1, 0.1 + 0.8 * scores).astype(float)

    fitted = ProbCalib(
        task="binary", method="isotonic_linear", max_bins=7, merge_rule="count",
        alpha=0.3, beta=0.7,
    ).fit(scores, targets)
    path = tmp_path / "model.json"
    fitted.save_model(path)

    loaded = ProbCalib.load_model(path)
    assert loaded.task == fitted.task
    assert loaded.method == fitted.method
    assert loaded.max_bins == fitted.max_bins
    assert loaded.merge_rule == fitted.merge_rule
    assert loaded.alpha == fitted.alpha
    assert loaded.beta == fitted.beta
    for name in ("bin_edges_", "bin_slopes_", "bin_intercepts_", "score_min_"):
        assert np.allclose(
            getattr(loaded.calibrator_, name), getattr(fitted.calibrator_, name)
        )
    assert np.allclose(loaded.predict(scores), fitted.predict(scores))


@pytest.mark.parametrize("method", ["isotonic", "isotonic_linear"])
def test_save_load_roundtrip_with_custom_bins(tmp_path, method):
    scores = [0.1, 0.4, 0.55, 0.75, 0.95]
    targets = [0, 0, 0, 1, 1]
    bins = np.array([0, 0.5, 1])
    fitted = ProbCalib(method=method, bins=bins, max_bins=1).fit(scores, targets)
    path = tmp_path / "custom_bins.npz"
    fitted.save_model(path)

    loaded = ProbCalib.load_model(path)
    assert loaded.max_bins == 1
    assert loaded.calibrator_.max_bins is None
    np.testing.assert_array_equal(loaded.bins, bins)
    np.testing.assert_array_equal(loaded.predict(scores), fitted.predict(scores))


def test_save_load_roundtrip_all_methods(tmp_path):
    rng = np.random.default_rng(6)
    scores = rng.uniform(size=2_000)
    targets = rng.binomial(1, scores).astype(float)
    logits = rng.normal(size=(1_000, 3))
    predictions = _softmax(1.5 * logits)
    labels = rng.integers(0, 3, size=1_000)

    cases = [
        (ProbCalib(task="binary", method="sigmoid"), scores, targets),
        (ProbCalib(task="binary", method="isotonic", max_bins=5), scores, targets),
        (ProbCalib(task="multiclass"), predictions, labels),
    ]
    for index, (fitted, y_pred, y_true) in enumerate(cases):
        fitted.fit(y_pred, y_true)
        path = tmp_path / f"model_{index}.json"
        fitted.save_model(path)

        loaded = ProbCalib.load_model(path)
        assert loaded.method == fitted.method
        assert np.allclose(loaded.predict(y_pred), fitted.predict(y_pred))


@pytest.mark.parametrize("max_bins", [5, None])
def test_save_load_roundtrip_multiclass_shared(tmp_path, max_bins):
    rng = np.random.default_rng(8)
    logits = rng.normal(size=(1_500, 3))
    predictions = _softmax(1.8 * logits)
    labels = rng.integers(0, 3, size=1_500)

    fitted = ProbCalib(
        task="multiclass", method="isotonic_linear", max_bins=max_bins
    ).fit(predictions, labels)
    path = tmp_path / "shared.json"
    fitted.save_model(path)

    loaded = ProbCalib.load_model(path)
    # the nested shared mapping travels with the file
    assert isinstance(loaded.calibrator_, SharedIsotonicLinearCalibrator)
    for name in ("bin_edges_", "bin_slopes_", "bin_intercepts_"):
        assert np.allclose(
            getattr(loaded.calibrator_.calibrator_, name),
            getattr(fitted.calibrator_.calibrator_, name),
        )
    assert loaded.calibrator_.calibrator_.max_bins == max_bins
    assert np.allclose(loaded.predict(predictions), fitted.predict(predictions))


# ------------------------------------------------------------------ verbose
def test_verbose_validation():
    _assert_raises(ValueError, ProbCalib, verbose=3)
    _assert_raises(ValueError, ProbCalib, verbose=-1)
    _assert_raises(ValueError, ProbCalib, task="multiclass", verbose="loud")


def test_verbose_is_threaded_to_the_calibrator():
    assert ProbCalib(verbose=2)._new_calibrator().verbose == 2
    assert ProbCalib(task="multiclass", verbose=1)._new_calibrator().verbose == 1


def test_verbose_0_is_silent(capsys):
    rng = np.random.default_rng(12)
    scores = rng.uniform(size=500)
    targets = rng.binomial(1, scores).astype(float)

    ProbCalib().fit(scores, targets)

    assert capsys.readouterr().out == ""


def test_verbose_1_prints_milestones(capsys):
    rng = np.random.default_rng(13)
    scores = rng.uniform(size=500)
    targets = rng.binomial(1, scores).astype(float)

    ProbCalib(verbose=1).fit(scores, targets)

    out = capsys.readouterr().out
    assert "[ProbCalib] fit: task='binary', method='isotonic_linear'" in out
    assert "fitted in" in out
    assert "[IsotonicLinearCalibrator] fitted" in out
    assert "blocks after PAV" not in out
    assert "solver" not in out  # level-2 detail stays hidden


def test_verbose_2_prints_details(capsys):
    rng = np.random.default_rng(14)
    scores = rng.uniform(size=500)
    targets = rng.binomial(1, scores).astype(float)

    ProbCalib(verbose=2).fit(scores, targets)

    out = capsys.readouterr().out
    assert "score range" in out
    assert "blocks after PAV" in out
    assert "solver:" in out
    assert "segment gaps" in out


@pytest.mark.parametrize("method", ["isotonic", "isotonic_linear"])
@pytest.mark.parametrize(
    "max_bins, bins, expected",
    [
        (2, None, "4 -> 2 fitted (max_bins=2 applied)"),
        (4, None, "4 -> 4 fitted (max_bins=4 not needed)"),
        (10, None, "4 -> 4 fitted (max_bins=10 not needed)"),
        (None, None, "4 -> 4 fitted (max_bins not set)"),
        (2, [0.0, 0.2, 0.5, 1.0],
         "3 -> 3 fitted (max_bins skipped because custom bins were provided)"),
    ],
)
def test_verbose_2_reports_isotonic_block_counts(capsys, method, max_bins, bins, expected):
    scores = np.repeat([0.15, 0.25, 0.35, 0.65, 0.85], 8)
    targets = (np.arange(8) < np.array([1, 4, 2, 5, 7])[:, None]).ravel()

    ProbCalib(method=method, verbose=2, max_bins=max_bins, bins=bins).fit(scores, targets)

    lines = capsys.readouterr().out.splitlines()
    reports = [line for line in lines if "blocks after PAV" in line]
    assert len(reports) == 1
    assert reports[0].endswith(f"blocks after PAV: {expected}")


def test_verbose_multiclass_pooled(capsys):
    rng = np.random.default_rng(15)
    logits = rng.normal(size=(400, 3))
    probs = _softmax(1.5 * logits)
    labels = rng.integers(0, 3, size=400)

    ProbCalib(task="multiclass", method="sigmoid", verbose=1).fit(probs, labels)

    out = capsys.readouterr().out
    assert "pooling 400 samples x 3 classes into 1200 scores" in out
    assert "positive share 33.3%" in out
    assert "[SigmoidCalibrator] fitted coef" in out


def test_verbose_survives_save_load(tmp_path, capsys):
    rng = np.random.default_rng(16)
    scores = rng.uniform(size=500)
    targets = rng.binomial(1, scores).astype(float)
    path = tmp_path / "m.json"

    ProbCalib(verbose=1).fit(scores, targets).save_model(path)
    assert "model saved to" in capsys.readouterr().out

    loaded = ProbCalib.load_model(path)
    assert "model loaded from" in capsys.readouterr().out
    assert loaded.verbose == 1


def test_load_model_rejects_mismatched_calibrator(tmp_path):
    rng = np.random.default_rng(7)
    scores = rng.uniform(size=500)
    targets = rng.binomial(1, scores).astype(float)
    fitted = ProbCalib(task="binary", method="sigmoid").fit(scores, targets)
    path = tmp_path / "hijacked.npz"
    fitted.save_model(path)

    with np.load(path, allow_pickle=False) as archive:
        entries = {name: archive[name] for name in archive.files}
    meta = json.loads(str(entries.pop("meta.json")[()]))
    meta["params"]["method"] = "isotonic"  # builds a different calibrator
    entries["meta.json"] = np.array(json.dumps(meta))
    with open(path, "wb") as stream:
        np.savez_compressed(stream, **entries)

    _assert_raises(ValueError, ProbCalib.load_model, path)


def test_saved_file_reads_with_plain_numpy(tmp_path):
    rng = np.random.default_rng(17)
    scores = rng.uniform(size=1_000)
    targets = rng.binomial(1, scores).astype(float)
    fitted = ProbCalib(max_bins=5).fit(scores, targets)
    path = tmp_path / "model.npz"
    fitted.save_model(path)

    # the archive is self-describing for anyone with numpy, no library code
    with np.load(path, allow_pickle=False) as archive:
        meta = json.loads(str(archive["meta.json"][()]))
        assert meta["format"] == "calibration_proba"
        assert meta["format_version"] == 2
        assert set(meta["coefficients"]) <= set(archive.files)
        assert "score_q10_" not in archive.files
        assert archive["score_q90_"].item() == fitted.calibrator_.score_q90_
        assert np.array_equal(
            archive["bin_slopes_"], fitted.calibrator_.bin_slopes_
        )
        assert archive["bin_slopes_"].dtype == fitted.calibrator_.bin_slopes_.dtype


def test_save_respects_exact_path(tmp_path):
    rng = np.random.default_rng(18)
    scores = rng.uniform(size=200)
    targets = rng.binomial(1, scores).astype(float)
    path = tmp_path / "model.bin"  # no .npz suffix

    ProbCalib().fit(scores, targets).save_model(path)

    assert path.exists()
    assert not (tmp_path / "model.bin.npz").exists()


def test_load_rejects_non_model_files(tmp_path):
    json_file = tmp_path / "config.json"
    json_file.write_text('{"foo": 1}', encoding="utf-8")
    _assert_raises(ValueError, ProbCalib.load_model, json_file)

    garbage = tmp_path / "garbage.npz"
    garbage.write_bytes(b"not a zip at all")
    _assert_raises(ValueError, ProbCalib.load_model, garbage)

    array_file = tmp_path / "array.npy"
    np.save(array_file, np.zeros(1))
    with pytest.raises(ValueError, match="must be an .npz model archive"):
        ProbCalib.load_model(array_file)


@pytest.mark.parametrize("problem", ["missing", "wrong shape", "wrong length"])
def test_load_rejects_invalid_fitted_arrays(tmp_path, problem):
    path = tmp_path / "invalid.npz"
    ProbCalib().fit([0.0, 0.25, 0.75, 1.0], [0, 0, 1, 1]).save_model(path)
    with np.load(path, allow_pickle=False) as archive:
        entries = {name: archive[name] for name in archive.files}
    if problem == "missing":
        meta = json.loads(entries["meta.json"].item())
        meta["coefficients"].remove("bin_slopes_")
        entries["meta.json"] = np.array(json.dumps(meta))
        del entries["bin_slopes_"]
    elif problem == "wrong shape":
        entries["bin_slopes_"] = entries["bin_slopes_"][None, :]
    else:
        entries["bin_slopes_"] = entries["bin_slopes_"][:-1]
    np.savez_compressed(path, **entries)

    with pytest.raises(ValueError, match="bin_slopes_|bin slopes"):
        ProbCalib.load_model(path)


def test_load_rejects_wrong_nested_calibrator(tmp_path):
    path = tmp_path / "invalid.npz"
    model = ProbCalib(task="multiclass", method="sigmoid")
    model.fit([[0.8, 0.2], [0.1, 0.9]], [0, 1]).save_model(path)
    with np.load(path, allow_pickle=False) as archive:
        entries = {name: archive[name] for name in archive.files}
    meta = json.loads(entries["meta.json"].item())
    meta["nested"]["class"] = "IsotonicLinearCalibrator"
    entries["meta.json"] = np.array(json.dumps(meta))
    np.savez_compressed(path, **entries)

    with pytest.raises(ValueError, match="nested SigmoidCalibrator"):
        ProbCalib.load_model(path)


@pytest.mark.parametrize(("task", "name"), [
    ("binary", "bin_points_"),
    ("multiclass", "class_rates_"),
    ("multiclass", "class_bins_"),
    ("multiclass", "calibrator__/l2"),
])
def test_load_requires_complete_current_state(tmp_path, task, name):
    scores = [0.2, 0.8] if task == "binary" else [[0.8, 0.2], [0.2, 0.8]]
    path = tmp_path / "incomplete.npz"
    ProbCalib(task=task, method="sigmoid").fit(scores, [0, 1]).save_model(path)
    with np.load(path, allow_pickle=False) as archive:
        entries = {key: archive[key] for key in archive.files}
    meta = json.loads(entries["meta.json"].item())
    if name.startswith("calibrator__/"):
        meta["nested"]["state"].remove(name.split("/")[-1])
    else:
        meta["coefficients"].remove(name)
    del entries[name]
    entries["meta.json"] = np.array(json.dumps(meta))
    np.savez_compressed(path, **entries)

    with pytest.raises(ValueError, match=name):
        ProbCalib.load_model(path)


@pytest.mark.parametrize(("field", "message"), [
    ("params", "model parameters must match"),
    ("nested", "nested"),
])
def test_load_requires_current_model_metadata(tmp_path, field, message):
    path = tmp_path / "incomplete.npz"
    ProbCalib().fit([0.0, 1.0], [0, 1]).save_model(path)
    with np.load(path, allow_pickle=False) as archive:
        entries = {key: archive[key] for key in archive.files}
    meta = json.loads(entries["meta.json"].item())
    if field == "params":
        del meta[field]["bins"]
    else:
        del meta[field]
    entries["meta.json"] = np.array(json.dumps(meta))
    np.savez_compressed(path, **entries)

    with pytest.raises(ValueError, match=message):
        ProbCalib.load_model(path)


@pytest.mark.parametrize("version", [0, 1, 99])
def test_load_rejects_unsupported_format_version(tmp_path, version):
    rng = np.random.default_rng(19)
    scores = rng.uniform(size=300)
    targets = rng.binomial(1, scores).astype(float)
    fitted = ProbCalib().fit(scores, targets)
    path = tmp_path / "future.npz"
    fitted.save_model(path)

    with np.load(path, allow_pickle=False) as archive:
        entries = {name: archive[name] for name in archive.files}
    meta = json.loads(str(entries["meta.json"][()]))
    meta["format_version"] = version
    entries["meta.json"] = np.array(json.dumps(meta))
    with open(path, "wb") as stream:
        np.savez_compressed(stream, **entries)

    _assert_raises(ValueError, ProbCalib.load_model, path)
