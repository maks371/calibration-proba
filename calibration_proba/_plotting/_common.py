"""Figure styles and layout helpers shared by calibration plots."""

import warnings
from math import ceil

from matplotlib import colormaps
from matplotlib import pyplot as plt
from matplotlib.gridspec import GridSpec


#: rcParams applied around every figure built here (never set globally)
_STYLE = {
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "axes.edgecolor": "0.80",
    "axes.linewidth": 1.0,
    "axes.grid": True,
    "grid.color": "0.88",
    "grid.linewidth": 0.8,
    "axes.axisbelow": True,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.titlesize": 12.5,
    "axes.titlepad": 10.0,
    "axes.labelsize": 10.5,
    "axes.labelcolor": "0.15",
    "xtick.labelsize": 9.5,
    "ytick.labelsize": 9.5,
    "xtick.color": "0.35",
    "ytick.color": "0.35",
    "legend.fontsize": 8.5,
}


_LEGEND_STYLE = dict(
    frameon=True, framealpha=0.95, edgecolor="0.85",
    borderpad=0.6, labelspacing=0.35,
)


#: positive-rate line on reliability diagrams
_ACCENT_GREEN = "#2ca02c"


#: frames of the zoom inset and of its indicator rectangle on the main
#: axes — one color makes the two read as a single callout
_INSET_COLOR = "#d62728"


_CLASS_COLORS = colormaps["tab10"]


#: line styles distinguishing per-class curves on overview panels — colors
#: alone fail when calibrated curves coincide (e.g. temperature scaling)
_CLASS_STYLES = ("-", "--", "-.", ":")


def _tight_layout(fig, *, rect=None):
    """``tight_layout`` that tolerates inset axes (they are incompatible
    with the layout engine and only produce a warning)."""
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=".*tight_layout.*")
        fig.tight_layout(rect=rect)


def _draw_stats_box(ax, text, corner):
    """Draw a stats box in the given corner."""
    x, y, ha, va = {
        "upper left": (0.03, 0.97, "left", "top"),
        "upper right": (0.97, 0.97, "right", "top"),
        "lower left": (0.03, 0.03, "left", "bottom"),
        "lower right": (0.97, 0.03, "right", "bottom"),
    }[corner]
    ax.text(
        x, y, text, transform=ax.transAxes, ha=ha, va=va,
        color="0.20", fontsize=9.0, linespacing=1.5,
        bbox=dict(boxstyle="round,pad=0.4", facecolor="white",
                  edgecolor="0.80", alpha=0.9),
    )


def _new_zoom_inset(ax):
    """Inset axes in the upper-left corner — the empty area of a diagram
    built from left-crowded scores.

    The inset carries a full frame in the same red as the indicator
    rectangle on the main axes, so the pair reads as one callout (the
    default style would leave only the left and bottom spines visible).
    """
    inset = ax.inset_axes([0.11, 0.55, 0.37, 0.37])
    inset.locator_params(axis="x", nbins=4)
    for spine in inset.spines.values():
        spine.set_visible(True)
        spine.set_color(_INSET_COLOR)
        spine.set_linewidth(1.1)
    return inset


def _frame_zoom_region(ax, inset):
    """Frame the zoomed region on the main axes.

    Only the frame is kept: the auto-generated connector lines tend to run
    through the inset tick labels.
    """
    indicator = ax.indicate_inset_zoom(
        inset, edgecolor=_INSET_COLOR, alpha=0.9, linewidth=1.2
    )
    # matplotlib >= 3.10 returns a single InsetIndicator; older versions
    # return a (rectangle, connectors) tuple
    connectors = getattr(indicator, "connectors", None)
    if connectors is None:
        _, connectors = indicator
    for connector in connectors:
        connector.set_visible(False)


def _multiclass_layout(n_classes, panel_width=3.9, panel_height=3.5):
    """Figure with one panel per class plus a full-width overview panel."""
    if n_classes <= 4:
        n_cols, n_rows = n_classes, 1
    else:
        n_cols, n_rows = 3, ceil(n_classes / 3)
    heights = [panel_height] * n_rows + [3.1]
    fig = plt.figure(
        figsize=(panel_width * n_cols, sum(heights) + 0.7 * n_rows)
    )
    grid = GridSpec(
        n_rows + 1, n_cols, figure=fig, height_ratios=heights,
        hspace=0.55, wspace=0.30,
    )
    class_axes = [
        fig.add_subplot(grid[i // n_cols, i % n_cols]) for i in range(n_classes)
    ]
    pooled = fig.add_subplot(grid[n_rows, :])
    return fig, class_axes, pooled
