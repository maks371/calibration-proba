"""Reliability diagrams for predicted probabilities and observed labels."""

import numpy as np
from matplotlib import pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import PercentFormatter

from .._calibrators.binary.isotonic import IsotonicCalibrator
from ..base import (
    _RELIABILITY_BINS,
    _bin_stats,
    _binned_ece,
    check_binary_targets,
    check_class_labels,
    crowded_window,
    to_1d_array,
    to_prob_matrix,
)
from ._common import (
    _ACCENT_GREEN,
    _CLASS_COLORS,
    _CLASS_STYLES,
    _LEGEND_STYLE,
    _STYLE,
    _draw_stats_box,
    _frame_zoom_region,
    _multiclass_layout,
    _new_zoom_inset,
    _tight_layout,
)


#: observed rate below the predicted one: the model promises too much
_OVER_COLOR = "#d6604d"


#: observed rate above the predicted one: the model is too shy
_UNDER_COLOR = "#4393c3"


#: bin-mean markers and the line joining them
_POINT_COLOR = "#2e3440"


_LINE_COLOR = "0.45"


_DIAG_COLOR = "0.55"


_HIST_COLOR = "#c9ced6"


def plot_calibration_curve(
    y_true,
    y_calibrated,
    n_bins: int = _RELIABILITY_BINS,
    strategy: str = "quantile",
    *,
    with_histogram: bool = False,
    with_stats: bool = True,
    zoom_inset: str = "auto",
    ax=None,
):
    """Reliability diagram: observed event rate versus predicted probability.

    Scores are binned (by quantiles or uniformly). Every bin contributes

    - a vertical gap bar from the perfect-calibration diagonal to the
      observed rate — blue for underprediction (observed rate above the
      prediction), red for overprediction;
    - a bin-mean marker, joined across bins by a thin line.

    A dash-dotted green horizontal line marks the overall positive rate.
    With ``with_stats`` an annotation box reports the expected calibration
    error (ECE) and the Brier score. Binary figures also show
    ``Minimum Brier``, the minimum Brier score across non-decreasing
    mappings fitted and evaluated on the plotted scores and targets.

    When the dense region of the scores is truly squeezed — the tightest
    band holding 90% of the mass spans under 30% of the score axis, which
    happens when the mean score is tiny next to a long sparse tail — the
    band is additionally shown in a zoom inset framed on the main axes.

    Parameters
    ----------
    y_true : array-like
        Targets: zeros and ones for binary input, integer labels (or a
        one-hot matrix) when ``y_calibrated`` is 2-D.
    y_calibrated : array-like
        Scores in [0, 1] to assess, typically calibrated probabilities. A 1-D array
        produces a single binary panel; a 2-D array of shape
        ``(n_samples, n_classes)`` produces one panel per class plus an
        "All classes" overview.
    n_bins : int, default=10
        Number of bins for the aggregated points.
    strategy : {"quantile", "uniform"}, default="quantile"
        Bin construction: equal sample counts or equal width.
    with_histogram : bool, default=False
        Add a strip showing the score distribution when the function creates
        a standalone binary figure.
    with_stats : bool, default=True
        Add the ECE and Brier annotation box, with the in-sample floor for
        binary input.
    zoom_inset : {"auto", True, False}, default="auto"
        Zoom-inset over the dense score region. ``"auto"`` adds it only
        when the tightest 90%-of-mass band spans under 30% of the score
        axis. ``True`` also tries the minimum-to-90th-percentile range if
        no automatic inset is available. ``False`` disables the inset.
        This parameter applies to binary panels.
    ax : matplotlib.axes.Axes, optional
        Axes to draw the binary diagram on (rejected for multiclass input,
        which needs a multi-panel figure). The histogram strip is skipped
        in this mode.

    Returns
    -------
    matplotlib.figure.Figure
    """
    predictions = np.asarray(y_calibrated)
    if zoom_inset not in ("auto", True, False):
        raise ValueError(
            f"zoom_inset must be 'auto', True or False, got {zoom_inset!r}"
        )
    if predictions.ndim == 2 and predictions.shape[1] > 1:
        if ax is not None:
            raise ValueError(
                "ax is only supported for 1-D (binary) y_calibrated; "
                "multiclass input builds its own multi-panel figure"
            )
        return _reliability_multiclass(
            y_true, predictions, n_bins, strategy, with_stats
        )
    return _reliability_binary(
        y_true, predictions, n_bins, strategy, with_histogram, with_stats,
        zoom_inset, ax,
    )


def _reliability_binary(y_true, scores, n_bins, strategy, with_histogram,
                        with_stats, zoom_inset, ax):
    scores = to_1d_array(scores, "y_calibrated")
    targets = check_binary_targets(y_true)
    if scores.shape != targets.shape:
        raise ValueError(
            f"y_true and y_calibrated must have the same length, "
            f"got {targets.size} and {scores.size}"
        )

    with plt.rc_context(_STYLE):
        if ax is None:
            if with_histogram:
                fig = plt.figure(figsize=(6.8, 6.0))
                grid = GridSpec(
                    2, 1, figure=fig, height_ratios=(3.4, 1.0), hspace=0.14
                )
                panel = fig.add_subplot(grid[0])
                strip = fig.add_subplot(grid[1], sharex=panel)
                plt.setp(panel.get_xticklabels(), visible=False)
                panel.tick_params(axis="x", length=0)
                _draw_score_histogram(strip, scores)
            else:
                fig, panel = plt.subplots(figsize=(6.5, 5.2))
        else:
            fig, panel = ax.figure, ax

        mean_p, mean_t, shares, bin_lo, bin_hi = _bin_stats(
            scores, targets, n_bins, strategy
        )
        window = _zoom_window(scores, zoom_inset)
        _draw_reliability_panel(
            panel, mean_p, mean_t, bin_lo, bin_hi,
            base_rate=float(targets.mean()),
            stats_text=(
                _binary_stats_text(scores, targets, mean_p, mean_t, shares)
                if with_stats else None
            ),
            stats_corner="upper right" if window else "upper left",
        )
        panel.legend(
            handles=_reliability_legend_handles(), loc="lower right",
            **_LEGEND_STYLE,
        )
        panel.set_title("Reliability diagram")

        if window is not None:
            inset = _new_zoom_inset(panel)
            _draw_reliability_core(
                inset, mean_p, mean_t, bin_lo, bin_hi, float(targets.mean())
            )
            win_lo, win_hi = window
            inset.set_xlim(win_lo, win_hi)
            in_region = (mean_p >= win_lo) & (mean_p <= win_hi)
            y_high = 1.15 * max(
                float(mean_t[in_region].max()) if in_region.any() else 0.0, 0.02
            )
            inset.set_ylim(0.0, min(y_high, 1.0))
            inset.tick_params(labelsize=7.5)
            _frame_zoom_region(panel, inset)

        if ax is None:
            _tight_layout(fig)
    return fig


def _reliability_multiclass(y_true, probs, n_bins, strategy, with_stats):
    probs = to_prob_matrix(probs, "y_calibrated")
    labels = check_class_labels(y_true, *probs.shape)
    n_classes = probs.shape[1]
    class_shares = np.bincount(labels, minlength=n_classes) / labels.size

    with plt.rc_context(_STYLE):
        fig, class_axes, pooled = _multiclass_layout(n_classes)

        class_ece = []
        for class_id in range(n_classes):
            member = labels == class_id
            mean_p, mean_t, shares, bin_lo, bin_hi = _bin_stats(
                probs[:, class_id], member, n_bins, strategy
            )
            ece = _binned_ece(mean_p, mean_t, shares)
            class_ece.append(ece)
            _draw_reliability_panel(
                class_axes[class_id], mean_p, mean_t, bin_lo, bin_hi,
                base_rate=float(class_shares[class_id]),
                stats_text=f"ECE {ece:.3f}" if with_stats else None,
            )
            class_axes[class_id].set_title(
                f"Class {class_id} ({class_shares[class_id]:.1%})"
            )

            # Reuse the per-class bins for the overview.
            color = _CLASS_COLORS(class_id % 10)
            pooled.plot(
                mean_p, mean_t, color=color, linewidth=1.8, zorder=4,
                linestyle=_CLASS_STYLES[class_id % len(_CLASS_STYLES)],
            )
            pooled.scatter(
                mean_p, mean_t, s=22, color=color, edgecolor="white",
                linewidth=0.7, zorder=5,
            )
        _draw_diagonal(pooled)
        pooled.set_xlim(-0.02, 1.02)
        pooled.set_ylim(-0.02, 1.02)
        pooled.set_xlabel("Predicted probability")
        pooled.set_ylabel("Observed event rate")
        pooled.set_title("All classes (one-vs-rest)")
        handles = [
            Line2D([], [], color=_CLASS_COLORS(k % 10), linewidth=1.8,
                   linestyle=_CLASS_STYLES[k % len(_CLASS_STYLES)],
                   marker="o", markersize=4, markeredgecolor="white",
                   label=f"Class {k} ({share:.1%})")
            for k, share in enumerate(class_shares)
        ]
        handles.append(
            Line2D([], [], color=_DIAG_COLOR, linestyle="--", linewidth=1.1,
                   label="Perfect calibration")
        )
        pooled.legend(
            handles=handles, loc="lower right", **_LEGEND_STYLE,
        )
        if with_stats:
            macro_ece = float(np.mean(class_ece))
            errors = probs.copy()
            errors[np.arange(labels.size), labels] -= 1.0
            np.square(errors, out=errors)
            brier = float(errors.sum(axis=1).mean())
            _draw_stats_box(
                pooled, f"ECE {macro_ece:.3f} (macro)\nBrier {brier:.3f}",
                "upper left",
            )

        grid = pooled.get_gridspec()
        panel_handles = _reliability_legend_handles("Class prevalence")
        if n_classes % grid.ncols:
            _tight_layout(fig)
            fig.legend(
                handles=panel_handles, loc="center",
                bbox_to_anchor=grid[n_classes].get_position(fig).bounds,
                **_LEGEND_STYLE,
            )
        else:
            height = fig.get_figheight()
            _tight_layout(fig, rect=(0, 0, 1, 1 - 0.70 / height))
            fig.legend(
                handles=panel_handles, loc="upper center", ncol=3,
                bbox_to_anchor=(0.5, 1 - 0.08 / height), **_LEGEND_STYLE,
            )
    return fig


def _draw_reliability_panel(ax, mean_p, mean_t, bin_lo, bin_hi, *,
                            base_rate, stats_text=None,
                            stats_corner="upper left"):
    """Draw a reliability panel with axis labels and optional statistics."""
    _draw_reliability_core(ax, mean_p, mean_t, bin_lo, bin_hi, base_rate)
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.02)
    ax.set_xlabel("Predicted probability")
    ax.set_ylabel("Observed event rate")
    if stats_text is not None:
        _draw_stats_box(ax, stats_text, stats_corner)


def _draw_reliability_core(ax, mean_p, mean_t, bin_lo, bin_hi, base_rate):
    """Panel content without labels: used for the zoom inset."""
    _draw_gap_bars(ax, mean_p, mean_t, bin_lo, bin_hi)
    _draw_bin_curve(ax, mean_p, mean_t)
    _draw_diagonal(ax)
    ax.axhline(base_rate, linestyle="-.", color=_ACCENT_GREEN,
               linewidth=1.1, zorder=1)


def _reliability_legend_handles(base_rate_label="Overall event rate"):
    return [
        Line2D([], [], color=_DIAG_COLOR, linestyle="--", linewidth=1.1,
               label="Perfect calibration"),
        Patch(facecolor=_UNDER_COLOR, alpha=0.85, label="Underprediction"),
        Patch(facecolor=_OVER_COLOR, alpha=0.85, label="Overprediction"),
        Line2D([], [], color=_LINE_COLOR, marker="o", linewidth=1.1,
               markersize=5, markerfacecolor=_POINT_COLOR, markeredgecolor="white",
               label="Observed event rate by bin"),
        Line2D([], [], color=_ACCENT_GREEN, linestyle="-.", linewidth=1.1,
               label=base_rate_label),
    ]


def _draw_gap_bars(ax, mean_p, mean_t, bin_lo, bin_hi):
    """Per-bin bars from the diagonal to the observed rate.

    Blue bars sit above the diagonal (underprediction), red bars below it
    (overprediction). Bars are centered
    on the bin-mean predicted probability — directly under their markers —
    and their widths are capped at a multiple of the median width so that
    one wide sparse-tail bin (common for quantile binning of skewed scores)
    does not stretch across the whole panel.
    """
    widths = np.maximum(bin_hi - bin_lo, 1e-3) * 0.92
    median = float(np.median(widths))
    widths = np.minimum(widths, 3.0 * median)
    colors = [
        _UNDER_COLOR if gap >= 0.0 else _OVER_COLOR for gap in mean_t - mean_p
    ]
    ax.bar(
        mean_p, mean_t - mean_p, width=widths, bottom=mean_p, color=colors,
        alpha=0.85, linewidth=0.0, zorder=3,
    )


def _draw_bin_curve(ax, mean_p, mean_t):
    ax.plot(mean_p, mean_t, color=_LINE_COLOR, linewidth=1.1, zorder=4)
    ax.scatter(
        mean_p, mean_t, s=26, color=_POINT_COLOR, edgecolor="white",
        linewidth=0.7, zorder=5,
    )


def _draw_diagonal(ax):
    ax.plot([0, 1], [0, 1], linestyle="--", color=_DIAG_COLOR,
            linewidth=1.1, zorder=2)


def _draw_score_histogram(ax, scores):
    """Strip under a reliability panel: distribution of the plotted scores."""
    counts, edges = np.histogram(scores, bins=30)
    shares = counts / max(counts.sum(), 1)
    ax.bar(
        (edges[:-1] + edges[1:]) / 2.0, shares, width=np.diff(edges) * 0.94,
        color=_HIST_COLOR, linewidth=0.0, zorder=3,
    )
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(0.0, max(float(shares.max()) * 1.15, 1e-3))
    ax.yaxis.set_major_formatter(PercentFormatter(xmax=1.0, decimals=0))
    ax.set_ylabel("share of samples", fontsize=9.5)
    ax.set_xlabel("Predicted probability")


def _brier_floor(scores, targets):
    """Minimum in-sample Brier score over non-decreasing score mappings."""
    fitted = IsotonicCalibrator().fit(scores, targets)
    return float(np.mean((fitted.predict(scores) - targets) ** 2))


def _binary_stats_text(scores, targets, mean_p, mean_t, shares):
    ece = _binned_ece(mean_p, mean_t, shares)
    brier = float(np.mean((scores - targets) ** 2))
    floor = _brier_floor(scores, targets)
    return f"ECE {ece:.3f}\nBrier {brier:.3f}\nMinimum Brier {floor:.3f}"


def _zoom_window(scores, zoom_inset):
    """Inset band ``(lo, hi)`` for the requested mode, or ``None``.

    ``"auto"`` keeps the band only when the dense region is truly squeezed
    (:func:`calibration_proba.base.crowded_window`). An explicit ``True``
    also tries ``[min, q90]`` if that interval has positive width.
    """
    if zoom_inset is False:
        return None
    window = crowded_window(scores)
    if zoom_inset is True and window is None:
        lo, hi = float(scores.min()), float(np.quantile(scores, 0.9))
        if lo < hi:
            return lo, hi
    return window
