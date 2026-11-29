"""Tests for the plotting helpers (matplotlib, Agg backend)."""

import io

import matplotlib

matplotlib.use("Agg")

import numpy as np  # noqa: E402
import pytest  # noqa: E402

from calibration_proba import ProbCalib, plot_calibration_curve  # noqa: E402
from calibration_proba.base import NotFittedError  # noqa: E402


def _assert_raises(exception_type, func, *args, **kwargs):
    try:
        func(*args, **kwargs)
    except exception_type:
        return
    raise AssertionError(f"expected {exception_type.__name__} to be raised")


def _saves_without_error(fig):
    buffer = io.BytesIO()
    fig.savefig(buffer, format="png")
    assert buffer.tell() > 0


def test_binary_reliability_diagram():
    rng = np.random.default_rng(0)
    scores = rng.beta(1, 15, size=5_000)
    targets = rng.binomial(1, np.clip(2.0 * scores, 0.0, 1.0)).astype(float)

    fig = plot_calibration_curve(targets, scores, n_bins=8, zoom_inset=True)

    assert len(fig.axes) == 1
    labels = [text.get_text() for text in fig.axes[0].get_legend().get_texts()]
    assert labels == [
        "Perfect calibration", "Underprediction", "Overprediction",
        "Observed event rate by bin", "Overall event rate",
    ]
    _saves_without_error(fig)


def test_binary_reliability_with_histogram():
    rng = np.random.default_rng(5)
    scores = rng.uniform(size=1_000)
    targets = rng.binomial(1, scores).astype(float)

    fig = plot_calibration_curve(
        targets, scores, with_histogram=True, with_stats=False
    )

    assert len(fig.axes) == 2  # reliability panel and score distribution
    _saves_without_error(fig)


def test_binary_reliability_on_provided_ax():
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(layout="constrained")
    try:
        mappable = plt.cm.ScalarMappable(norm=matplotlib.colors.Normalize(0, 1))
        fig.colorbar(mappable, ax=ax)
        engine = fig.get_layout_engine()
        out = plot_calibration_curve([0, 1, 0, 1], [0.1, 0.2, 0.8, 0.9], ax=ax)

        assert out is fig
        assert fig.get_layout_engine() is engine
        stats, = ax.texts
        assert "Minimum Brier 0.125" in stats.get_text()
        _saves_without_error(fig)
    finally:
        plt.close(fig)


@pytest.mark.parametrize("n_classes", [4, 5])
def test_multiclass_reliability_diagram(n_classes):
    rng = np.random.default_rng(2)
    logits = rng.normal(size=(2_000, n_classes))
    probs = np.exp(logits)
    probs /= probs.sum(axis=1, keepdims=True)
    labels = rng.integers(0, n_classes, size=2_000)

    fig = plot_calibration_curve(labels, probs, n_bins=8)

    assert len(fig.axes) == n_classes + 1  # class panels and overview
    assert all(ax.get_legend() is None for ax in fig.axes[:-1])
    legend, = fig.legends
    assert "Class prevalence" in [text.get_text() for text in legend.get_texts()]
    _saves_without_error(fig)


def test_multiclass_reliability_rejects_ax():
    import matplotlib.pyplot as plt

    rng = np.random.default_rng(6)
    probs = rng.dirichlet(np.ones(3), size=500)
    labels = rng.integers(0, 3, size=500)
    _, ax = plt.subplots()

    _assert_raises(
        ValueError, plot_calibration_curve, labels, probs, ax=ax
    )
    plt.close(ax.figure)


def test_multiclass_reliability_rejects_mismatched_labels():
    probs = np.full((2, 3), 1.0 / 3.0)

    with pytest.raises(ValueError, match="same number of samples"):
        plot_calibration_curve([0], probs)


@pytest.mark.parametrize("scores", [
    [0.0, -0.1],
    [0.0, 1.1],
    [[1.0, 0.0], [-0.1, 1.0]],
    [[1.0, 0.0], [0.0, 1.1]],
])
def test_reliability_requires_scores_in_unit_interval(scores):
    with pytest.raises(
        ValueError, match=r"y_calibrated must contain only values in \[0, 1\]"
    ):
        plot_calibration_curve([0, 1], scores)


def test_prob_calib_plot_binary_all_methods():
    rng = np.random.default_rng(3)
    scores = rng.beta(1, 10, size=4_000)
    targets = rng.binomial(1, np.clip(1.5 * scores, 0.0, 1.0)).astype(float)

    for method in ("isotonic_linear", "sigmoid", "isotonic", "temperature_scaling"):
        calib = ProbCalib(task="binary", method=method).fit(scores, targets)
        fig = calib.plot()
        if method == "temperature_scaling":
            expected = f"T = {calib.calibrator_.temperature_:.3f}"
            assert fig.axes[0].get_legend().get_title().get_text() == expected
        _saves_without_error(fig)


@pytest.mark.parametrize("n_blocks", [1, 3, 40])
def test_isotonic_mapping_shows_block_count_and_observed_points(n_blocks):
    if n_blocks == 1:
        scores = np.array([0.1, 0.9])
        targets = np.array([1, 0])  # decreasing rates pool into one block
    else:
        levels = np.arange(1, n_blocks + 1)
        scores = np.repeat(np.linspace(0.05, 0.95, n_blocks), n_blocks)
        targets = (np.arange(n_blocks) < levels[:, None]).ravel()
    calib = ProbCalib(task="binary", method="isotonic").fit(scores, targets)

    fig = calib.plot(zoom_inset=False)
    ax = fig.axes[0]
    legend = ax.get_legend()
    assert legend.get_title().get_text() == f"Fitted blocks · {n_blocks}"
    assert len(ax.collections) == 1  # observed bin points
    labels = [text.get_text() for text in legend.get_texts()]
    assert len(labels) == 2  # fitted mapping and observed bin points
    if n_blocks == 3:  # ties collapse the original ten quantile bins
        assert "Observed event rate (3 quantile bins)" in labels


def test_prob_calib_plot_multiclass():
    rng = np.random.default_rng(4)
    logits = rng.normal(size=(1_500, 3))
    probs = np.exp(logits)
    probs /= probs.sum(axis=1, keepdims=True)
    labels = np.clip(
        (probs.cumsum(axis=1) < rng.uniform(size=(1_500, 1))).sum(axis=1), 0, 2
    )
    predictions = probs**2.0  # overconfident but informative

    calib = ProbCalib(task="multiclass").fit(predictions, labels)

    _saves_without_error(calib.plot())


def test_temperature_mapping_shows_all_class_slices_when_curves_overlap():
    # Near-uniform predictions produce close slices across classes.
    rng = np.random.default_rng(8)
    probs = rng.dirichlet(np.full(3, 50.0), size=500)
    uniforms = rng.uniform(size=500)
    labels = np.clip(
        (probs.cumsum(axis=1) < uniforms[:, None]).sum(axis=1), 0, 2
    )

    calib = ProbCalib(task="multiclass").fit(probs, labels)
    fig = calib.plot()

    assert len(fig.axes) == probs.shape[1] + 1
    overview = fig.axes[-1]
    assert [line.get_label() for line in overview.get_lines()] == [
        f"Class {class_id}" for class_id in range(probs.shape[1])
    ]
    for panel, line in zip(fig.axes[:-1], overview.get_lines()):
        panel_line, = panel.get_lines()
        np.testing.assert_array_equal(panel_line.get_xydata(), line.get_xydata())
    _saves_without_error(fig)


def test_prob_calib_plot_multiclass_pooled_methods():
    # pooled methods draw the single shared function on the pooled domain
    rng = np.random.default_rng(9)
    logits = rng.normal(size=(1_500, 3))
    probs = np.exp(logits)
    probs /= probs.sum(axis=1, keepdims=True)
    labels = rng.integers(0, 3, size=1_500)

    for method in ("sigmoid", "isotonic_linear"):
        calib = ProbCalib(task="multiclass", method=method).fit(probs, labels)
        fig = calib.plot()

        assert len(fig.axes) == 1
        _saves_without_error(fig)


def test_temperature_mapping_shows_class_points(tmp_path):
    # Each class panel shows its own points and the overview highlights the top three.
    rng = np.random.default_rng(6)
    n = 1_500
    logits = rng.normal(size=(n, 4))
    probs = np.exp(logits)
    probs /= probs.sum(axis=1, keepdims=True)
    labels = np.clip(
        (probs.cumsum(axis=1) < rng.uniform(size=(n, 1))).sum(axis=1), 0, 3
    )

    calib = ProbCalib(task="multiclass").fit(probs, labels)
    fig = calib.plot()

    from matplotlib import colormaps

    colors = colormaps["tab10"]
    for class_id, ax in enumerate(fig.axes[:-1]):
        collection, = ax.collections
        np.testing.assert_allclose(collection.get_facecolors()[0], colors(class_id))

    points = fig.axes[-1].collections
    top = np.argsort(-calib.calibrator_.class_rates_)[:3]
    assert len(points) == len(top)
    for collection, class_id in zip(points, top):
        np.testing.assert_allclose(collection.get_facecolors()[0], colors(int(class_id)))
    _saves_without_error(fig)

    # the class bin points survive the .npz roundtrip
    path = str(tmp_path / "temperature.npz")
    calib.save_model(path)
    _saves_without_error(ProbCalib.load_model(path).plot())


def test_plot_before_fit_raises():
    _assert_raises(NotFittedError, ProbCalib().plot)


def test_reliability_length_mismatch_raises():
    _assert_raises(
        ValueError,
        plot_calibration_curve,
        np.array([0.0, 1.0]),
        np.array([0.1, 0.2, 0.3]),
    )


def test_reliability_unknown_strategy_raises():
    rng = np.random.default_rng(7)
    scores = rng.uniform(size=100)
    targets = rng.binomial(1, scores).astype(float)

    _assert_raises(
        ValueError,
        plot_calibration_curve,
        targets,
        scores,
        strategy="bogus",
    )


def test_zoom_inset_auto_reads_squeeze():
    # auto adds the inset when the tightest 90%-mass band spans under 30%
    # of the axis: squeezed scores and left-crowded PD-style scores both
    # get one, a distribution spread over the whole axis does not
    rng = np.random.default_rng(3)
    squeezed = np.concatenate([
        rng.beta(1.05, 120.0, size=19_800), rng.uniform(0.30, 0.50, size=200),
    ])
    crowded = rng.beta(1.1, 28.0, size=40_000)
    spread = rng.uniform(size=20_000)
    spread_targets = rng.binomial(1, spread).astype(float)

    squeezed_fig = plot_calibration_curve(
        np.ones(squeezed.size, dtype=float), squeezed
    )
    crowded_fig = plot_calibration_curve(
        rng.binomial(1, np.clip(2.0 * crowded, 0.0, 1.0)).astype(float),
        crowded,
    )
    spread_fig = plot_calibration_curve(spread_targets, spread)

    # the inset hangs off the panel as a child axes
    assert len(squeezed_fig.axes[0].child_axes) == 1
    assert len(crowded_fig.axes[0].child_axes) == 1
    assert len(spread_fig.axes[0].child_axes) == 0
    _saves_without_error(squeezed_fig)
    _saves_without_error(crowded_fig)
    _saves_without_error(spread_fig)


def test_zoom_inset_forced_off_and_unknown_mode():
    rng = np.random.default_rng(3)
    squeezed = np.concatenate([
        rng.beta(1.05, 120.0, size=19_800), rng.uniform(0.30, 0.50, size=200),
    ])
    targets = np.ones(squeezed.size, dtype=float)

    off_fig = plot_calibration_curve(targets, squeezed, zoom_inset=False)
    assert len(off_fig.axes[0].child_axes) == 0
    _saves_without_error(off_fig)

    _assert_raises(
        ValueError,
        plot_calibration_curve,
        targets,
        squeezed,
        zoom_inset="bogus",
    )


@pytest.mark.parametrize("zoom_inset", ["auto", True])
def test_reliability_skips_zero_width_inset(zoom_inset):
    import matplotlib.pyplot as plt

    scores = [0.1] * 95 + [0.9] * 5
    targets = [0] * 95 + [1] * 5
    fig = plot_calibration_curve(targets, scores, zoom_inset=zoom_inset)
    try:
        assert len(fig.axes[0].child_axes) == 0
    finally:
        plt.close(fig)


def test_plot_after_load_model_keeps_zoom_band(tmp_path):
    # the zoom band travels through the .npz state (NaN when absent) and
    # must not break the mapping plot on a reloaded model
    rng = np.random.default_rng(3)
    scores = np.concatenate([
        rng.beta(1.05, 120.0, size=9_900), rng.uniform(0.30, 0.50, size=100),
    ])
    targets = rng.binomial(1, np.clip(3.0 * scores, 0.0, 1.0)).astype(float)

    path = str(tmp_path / "calib.npz")
    ProbCalib(task="binary", method="isotonic_linear").fit(scores, targets) \
        .save_model(path)
    reloaded = ProbCalib.load_model(path)

    _saves_without_error(reloaded.plot())


@pytest.mark.parametrize(("extra_width", "expected_insets"), [(0.0, 0), (1e-6, 1)])
def test_mapping_plot_handles_inset_without_grid_points(extra_width, expected_insets):
    import matplotlib.pyplot as plt

    scores = np.r_[0.0, np.tile([0.12345, 0.12345 + extra_width], 49), 1.0]
    labels = np.tile([0, 1], 50)
    fitted = ProbCalib().fit(scores, labels)

    fig = fitted.plot()
    try:
        assert len(fig.axes[0].child_axes) == expected_insets
        _saves_without_error(fig)
    finally:
        plt.close(fig)


def test_mapping_shows_observed_bin_points(tmp_path):
    rng = np.random.default_rng(3)
    scores = rng.beta(1.1, 28.0, size=4_000)
    targets = rng.binomial(1, np.clip(1.5 * scores, 0.0, 1.0)).astype(float)

    calib = ProbCalib(task="binary", method="isotonic_linear") \
        .fit(scores, targets)
    fig = calib.plot()

    stars = fig.axes[0].collections
    assert len(stars) == 1
    assert stars[0].get_offsets().shape == (10, 2)  # 10 quantile bins
    amber = np.array([0xE0, 0x82, 0x14]) / 255.0
    assert np.allclose(stars[0].get_facecolors()[0][:3], amber, atol=1e-6)
    _saves_without_error(fig)

    # The legend uses the plotted marker, including its shape and color.
    handles, labels = fig.axes[0].get_legend_handles_labels()
    observed_label = "Observed event rate (10 quantile bins)"
    assert dict(zip(labels, handles))[observed_label] is stars[0]

    # the observed points survive the .npz roundtrip
    path = str(tmp_path / "points.npz")
    calib.save_model(path)
    _saves_without_error(ProbCalib.load_model(path).plot())


def test_shared_mapping_shows_top3_class_points(tmp_path):
    rng = np.random.default_rng(4)
    n = 2_000
    logits = rng.normal(size=(n, 5))
    probs = np.exp(logits)
    probs /= probs.sum(axis=1, keepdims=True)
    labels = np.clip(
        (probs.cumsum(axis=1) < rng.uniform(size=(n, 1))).sum(axis=1), 0, 4
    )

    calib = ProbCalib(task="multiclass", method="isotonic_linear") \
        .fit(probs, labels)
    fig = calib.plot()

    ax = fig.axes[0]
    assert ax.get_ylabel() == "Mapped class score (before normalization)"
    stars = ax.collections
    assert len(stars) == 3  # top-3 classes by event rate, in class colors
    from matplotlib import colormaps

    rates = calib.calibrator_.class_rates_
    top = np.argsort(-rates)[:3]
    handles, labels = ax.get_legend_handles_labels()
    legend_entries = dict(zip(labels, handles))
    for collection, class_id in zip(stars, top):
        assert legend_entries[f"Observed bin rates · Class {class_id}"] is collection
        face = collection.get_facecolors()[0][:3]
        assert np.allclose(
            face, colormaps["tab10"](int(class_id))[:3], atol=1e-6
        )
        assert collection.get_offsets().shape[0] == 10
    _saves_without_error(fig)

    # class bin points survive the .npz roundtrip
    path = str(tmp_path / "shared.npz")
    calib.save_model(path)
    _saves_without_error(ProbCalib.load_model(path).plot())
