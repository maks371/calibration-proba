"""Plots of fitted calibration functions and their training statistics."""

import numpy as np
from matplotlib import pyplot as plt

from .._calibrators.binary import (
    BinaryTemperatureScalingCalibrator,
    IsotonicCalibrator,
    IsotonicLinearCalibrator,
    SigmoidCalibrator,
)
from .._calibrators.multiclass import (
    SharedIsotonicLinearCalibrator,
    SharedSigmoidCalibrator,
    TemperatureScalingCalibrator,
)
from ._common import (
    _CLASS_COLORS,
    _CLASS_STYLES,
    _LEGEND_STYLE,
    _STYLE,
    _frame_zoom_region,
    _multiclass_layout,
    _new_zoom_inset,
    _tight_layout,
)


_CURVE_COLOR = "#1f77b4"
_SHARED_CURVE_COLOR = "#343a46"


#: observed calibration points on mapping plots (binary panels)
_OBSERVED_COLOR = "#e08214"


_METHOD_LABELS = {
    IsotonicLinearCalibrator: "Piecewise-linear isotonic calibration",
    SigmoidCalibrator: "Sigmoid calibration",
    IsotonicCalibrator: "Isotonic calibration",
    BinaryTemperatureScalingCalibrator: "Temperature scaling",
    TemperatureScalingCalibrator: "Temperature scaling",
    SharedSigmoidCalibrator: "Shared sigmoid calibration",
    SharedIsotonicLinearCalibrator: "Shared piecewise-linear isotonic calibration",
}


def _plot_fitted_mapping(calibrator, n_points: int = 1000,
                         zoom_inset="auto"):
    """Visualize a fitted calibration mapping and observed bin points."""
    if isinstance(
        calibrator,
        (TemperatureScalingCalibrator, SharedSigmoidCalibrator, SharedIsotonicLinearCalibrator),
    ):
        return _mapping_multiclass(calibrator, n_points, zoom_inset)
    return _mapping_binary(calibrator, n_points, zoom_inset=zoom_inset)


def _mapping_binary(calibrator, n_points, *, title=None, zoom_inset="auto",
                    class_points=None):
    """Draw a 1-D fitted mapping on its training score range.

    Observed calibration points — per-quantile-bin mean score versus target
    rate from the training data — are overlaid as diamonds, so the fitted
    curve can be read against the data it was built from. Pooled multiclass
    methods pass ``class_points`` to show observations by class.
    """
    with plt.rc_context(_STYLE):
        xs = np.linspace(calibrator.score_min_, calibrator.score_max_, n_points)
        ys = calibrator.predict(xs)
        n_blocks = _fitted_block_count(calibrator)
        legend_title = None
        if n_blocks is not None:
            legend_title = f"Fitted blocks · {n_blocks}"
        elif isinstance(calibrator, BinaryTemperatureScalingCalibrator):
            legend_title = _temperature_label(calibrator)

        if class_points is None:
            points = calibrator.bin_points_
            n_observed = np.count_nonzero(np.isfinite(points).all(axis=0))
            bin_label = "quantile bin" if n_observed == 1 else "quantile bins"
            observed = [(points, _OBSERVED_COLOR,
                         f"Observed event rate ({n_observed} {bin_label})")]
            xlabel = "Raw probability"
            ylabel = "Calibrated probability"
            curve_color = _CURVE_COLOR
            curve_label = "Fitted mapping"
        else:
            observed = class_points
            xlabel = "Raw class probability"
            ylabel = "Mapped class score (before normalization)"
            curve_color = _SHARED_CURVE_COLOR
            curve_label = "Fitted mapping shared across classes"

        fig, ax = plt.subplots(figsize=(6.5, 5.2))
        ax.plot(xs, ys, color=curve_color, linewidth=2.2, zorder=4,
                solid_capstyle="round", label=curve_label)
        for points, color, label in observed:
            _draw_bin_points(ax, points, color, label=label)
        ax.set_xlim(xs[0], xs[-1])
        ax.set_ylim(-0.02, 1.02)
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        ax.set_title(title or _method_label(calibrator))

        # the training quantiles stored by ``fit`` carry the score
        # distribution: mappings are drawn on a uniform grid, where a
        # data-driven crowdedness test is meaningless; the stored band is
        # a two-float array with NaN meaning "no band"
        stored = np.asarray(calibrator.score_zoom_band_, dtype=float)
        band = (
            (float(stored[0]), float(stored[1]))
            if np.isfinite(stored).all() else None
        )
        if zoom_inset is False:
            band = None
        elif zoom_inset is True and band is None:
            band = (calibrator.score_min_, calibrator.score_q90_)
        # A band must have positive width and cover only part of the axis.
        if band is not None and (
            band[0] >= band[1]
            or (band[0] <= calibrator.score_min_ and band[1] >= calibrator.score_max_)
        ):
            band = None

        ax.legend(
            loc="lower right" if band else "upper left",
            title=legend_title, alignment="left", **_LEGEND_STYLE,
        )

        if band is not None:
            inset = _new_zoom_inset(ax)
            inset.plot(xs, ys, color=curve_color, linewidth=2.0)
            for points, color, _ in observed:
                _draw_bin_points(inset, _bin_points_in_band(points, band), color)
            inset.set_xlim(band)
            in_region = (xs >= band[0]) & (xs <= band[1])
            visible_y = ys[in_region] if in_region.any() else calibrator.predict(band)
            y_high = 1.1 * max(float(visible_y.max()), 0.02)
            inset.set_ylim(0.0, min(y_high, 1.0))
            inset.grid(True)
            inset.tick_params(labelsize=7.5)
            _frame_zoom_region(ax, inset)

        _tight_layout(fig)
    return fig


def _fitted_block_count(calibrator):
    """Return the number of fitted blocks for an isotonic method."""
    if isinstance(calibrator, IsotonicLinearCalibrator):
        return calibrator.bin_edges_.size + 1
    if isinstance(calibrator, IsotonicCalibrator):
        return np.count_nonzero(np.diff(calibrator.y_thresholds_)) + 1
    return None


def _draw_bin_points(ax, points, color, *, label=None):
    """Observed calibration points: a diamond at (mean score, target rate).

    Multiclass panels use a distinct color for each class.
    """
    xs, ys = points
    keep = np.isfinite(xs) & np.isfinite(ys)
    if not keep.any():
        return
    ax.scatter(
        xs[keep], ys[keep], marker="D", s=22, facecolor=color,
        edgecolor="white", linewidth=0.5, zorder=6, label=label,
        # a bin mean can sit right on the score boundary: the marker must
        # render whole instead of being cut in half by the axis spine
        clip_on=False,
    )


def _bin_points_in_band(points, band):
    """The finite observed points whose mean score falls inside ``band``."""
    xs, ys = points
    keep = (
        np.isfinite(xs) & np.isfinite(ys) & (xs >= band[0]) & (xs <= band[1])
    )
    return np.stack([xs[keep], ys[keep]])


def _top_class_points(calibrator):
    """Return points, colors and labels for up to three most frequent classes."""
    rates = calibrator.class_rates_
    bins = calibrator.class_bins_
    top = np.argsort(-rates)[: min(3, rates.size)]
    return [
        (bins[class_id], _CLASS_COLORS(int(class_id) % 10),
         f"Observed bin rates · Class {class_id}")
        for class_id in top
    ]


def _mapping_multiclass(calibrator, n_points, zoom_inset="auto"):
    with plt.rc_context(_STYLE):
        # pooled methods fit one 1-D function on all class scores together:
        # draw that function itself on the pooled training score range
        if isinstance(
            calibrator, (SharedSigmoidCalibrator, SharedIsotonicLinearCalibrator)
        ):
            # the pooled fit blends every class into one mixture, whose bin
            # points would be meaningless on the shared curve — draw the
            # top-3 classes by event rate instead, each in its class color
            return _mapping_binary(
                calibrator.calibrator_,
                n_points,
                title=_method_label(calibrator),
                zoom_inset=zoom_inset,
                class_points=_top_class_points(calibrator),
            )
        curves = [
            _class_slice_curve(calibrator, class_id, n_points)
            for class_id in range(calibrator.prob_mean_.size)
        ]
        return _mapping_per_class(calibrator, curves)


def _mapping_per_class(calibrator, curves):
    """Per-class slice panels plus a full-width overview of all curves."""
    n_classes = calibrator.prob_mean_.size
    fig, axes, pooled = _multiclass_layout(n_classes)
    class_bins = calibrator.class_bins_

    for class_id, (xs, ys) in enumerate(curves):
        color = _CLASS_COLORS(class_id % 10)
        ax = axes[class_id]
        ax.plot(xs, ys, color=color, linewidth=2.2, zorder=4,
                solid_capstyle="round")
        _draw_bin_points(ax, class_bins[class_id], color)
        ax.set_xlim(0.0, 1.0)
        ax.set_ylim(-0.02, 1.02)
        ax.set_xlabel("Raw class probability")
        ax.set_ylabel("Calibrated class probability")
        ax.set_title(
            f"Class {class_id} (mean prediction {calibrator.prob_mean_[class_id]:.1%})"
        )

    for class_id, (xs, ys) in enumerate(curves):
        pooled.plot(
            xs, ys, color=_CLASS_COLORS(class_id % 10), linewidth=2.0,
            linestyle=_CLASS_STYLES[class_id % len(_CLASS_STYLES)],
            label=f"Class {class_id}",
        )
    for points, color, label in _top_class_points(calibrator):
        _draw_bin_points(pooled, points, color, label=label)
    pooled.set_xlim(0.0, 1.0)
    pooled.set_ylim(-0.02, 1.02)
    pooled.set_xlabel("Raw class probability")
    pooled.set_ylabel("Calibrated class probability")
    pooled.set_title(f"{_method_label(calibrator)} · One-vs-rest slices")
    pooled.legend(
        loc="upper left", title=_temperature_label(calibrator),
        alignment="left", ncol=2, **_LEGEND_STYLE,
    )

    return fig


def _class_slice_curve(calibrator, class_id, n_points):
    """Calibrated probability of ``class_id`` along a one-vs-rest slice.

    The class probability runs from its minimum to its maximum observed
    value while the remaining probability mass is distributed between the
    other classes proportionally to their training means.
    """
    mean = calibrator.prob_mean_
    low = float(calibrator.prob_min_[class_id])
    high = float(calibrator.prob_max_[class_id])
    xs = np.linspace(low, high, n_points)

    others = np.delete(mean, class_id)
    total = others.sum()
    weights = others / total if total > 1e-12 else np.full(others.size, 1.0 / others.size)
    probs = weights[None, :] * (1.0 - xs)[:, None]
    probs = np.column_stack(
        [probs[:, :class_id], xs, probs[:, class_id:]]
    )
    return xs, calibrator.predict(probs)[:, class_id]


def _method_label(calibrator):
    for cls, label in _METHOD_LABELS.items():
        if isinstance(calibrator, cls):
            return label
    return type(calibrator).__name__


def _temperature_label(calibrator):
    return f"T = {calibrator.temperature_:.3f}"
