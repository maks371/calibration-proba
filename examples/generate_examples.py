"""Generate example figures for the calibration_proba documentation.

Run from the project root:

    PYTHONPATH=. .venv/bin/python examples/generate_examples.py
"""

import matplotlib

matplotlib.use("Agg")

import numpy as np
from matplotlib import pyplot as plt  # only to compose multi-panel figures
from scipy.special import expit, softmax

from calibration_proba import ProbCalib, plot_calibration_curve
from calibration_proba._plotting._common import _LEGEND_STYLE, _STYLE
from calibration_proba._plotting.mapping import _method_label
from calibration_proba._plotting.reliability import _reliability_legend_handles

OUT_DIR = "examples"
DPI = 180

# class priors for the imbalanced multiclass scenario
_IMBALANCED_PRIORS = [0.55, 0.20, 0.12, 0.08, 0.05]


def _calibration_test_split(scores, labels):
    """Split the generated observations into calibration and test samples."""
    cutoff = 2 * len(labels) // 3
    return (scores[:cutoff], labels[:cutoff]), (scores[cutoff:], labels[cutoff:])


def _binary_scores(kind, n, rng):
    """Synthetic binary scores with a known miscalibration pattern.

    Returns ``(scores, labels)`` — the raw model output and the binary
    labels drawn from the true probability behind it.
    """
    if kind == "pd_style":
        # credit-scoring-like data: scores heavily skewed towards zero
        scores = rng.beta(1.1, 28.0, size=n)
        truth = np.clip(1.5 * scores + 0.004, 0.0, 1.0)
    else:
        z = rng.normal(size=n)
        truth = expit(z)
        if kind == "overconfident":
            scores = expit(2.6 * z)         # pushed away from 0.5
        elif kind == "underconfident":
            scores = expit(0.45 * z)        # squeezed towards 0.5
        elif kind == "distorted":
            scores = np.clip(0.75 * truth + 0.12, 0.0, 1.0)  # crosses the diagonal
        else:
            raise ValueError(f"unknown binary scenario {kind!r}")
    labels = rng.binomial(1, truth).astype(float)
    return scores, labels


def _multiclass_data(priors, logit_scale, n, seed):
    """Sample Gaussian clusters using the given class probabilities.

    The predictions use the exact posterior logits multiplied by
    ``logit_scale`` to simulate overconfidence when the scale exceeds 1.
    """
    rng = np.random.default_rng(seed)
    priors = np.asarray(priors, dtype=float)
    priors = priors / priors.sum()
    n_classes = len(priors)
    labels = rng.choice(n_classes, size=n, p=priors)
    centers = rng.normal(scale=1.6, size=(n_classes, 2))
    cluster_std = 1.2
    points = centers[labels] + rng.normal(scale=cluster_std, size=(n, 2))
    squared_distances = ((points[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2)
    posterior_logits = np.log(priors) - squared_distances / (2 * cluster_std**2)
    predictions = softmax(logit_scale * posterior_logits, axis=1)
    return predictions, labels


def binary_reliability():
    """PD-style skewed scores after isotonic-linear calibration."""
    raw, targets = _binary_scores("pd_style", 40_000, np.random.default_rng(11))
    calibration_data, (test_raw, test_targets) = _calibration_test_split(raw, targets)
    calib = ProbCalib(task="binary", method="isotonic_linear").fit(*calibration_data)

    fig = plot_calibration_curve(test_targets, calib.predict(test_raw), n_bins=10)
    fig.savefig(f"{OUT_DIR}/binary_reliability.png", dpi=DPI)


def binary_before_after():
    """Overconfident scores before and after isotonic-linear calibration."""
    raw, targets = _binary_scores("overconfident", 20_000, np.random.default_rng(21))
    calibration_data, (test_raw, test_targets) = _calibration_test_split(raw, targets)
    calib = ProbCalib(task="binary", method="isotonic_linear").fit(*calibration_data)

    with plt.rc_context(_STYLE):
        fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.7), sharey=True)
        plot_calibration_curve(test_targets, test_raw, n_bins=10, ax=axes[0])
        axes[0].set_title("Before calibration")
        plot_calibration_curve(test_targets, calib.predict(test_raw), n_bins=10, ax=axes[1])
        axes[1].set_title(f"After · {_method_label(calib.calibrator_)}")
        for ax in axes:
            ax.get_legend().remove()
        fig.tight_layout(rect=(0, 0.13, 1, 1))
        fig.legend(
            handles=_reliability_legend_handles(), loc="lower center", ncol=5,
            bbox_to_anchor=(0.5, 0.015), **_LEGEND_STYLE,
        )
    fig.savefig(f"{OUT_DIR}/binary_before_after.png", dpi=DPI)


def binary_mappings():
    """Fitted mappings of the binary methods on PD-style data."""
    raw, targets = _binary_scores("pd_style", 40_000, np.random.default_rng(11))
    calibration_data, _ = _calibration_test_split(raw, targets)

    iso = ProbCalib(task="binary", method="isotonic_linear").fit(*calibration_data)
    iso.plot().savefig(f"{OUT_DIR}/binary_mapping_isotonic_linear.png", dpi=DPI)

    sig = ProbCalib(task="binary", method="sigmoid").fit(*calibration_data)
    sig.plot().savefig(f"{OUT_DIR}/binary_mapping_sigmoid.png", dpi=DPI)

    # plain isotonic regression as a staircase: with a generous 100-block
    # cap it follows the data closely, but the curve is far busier than the
    # smoothed isotonic_linear mapping above
    iso100 = ProbCalib(task="binary", method="isotonic", max_bins=100)
    iso100.fit(*calibration_data)
    iso100.plot().savefig(
        f"{OUT_DIR}/binary_mapping_isotonic_100.png", dpi=DPI
    )

    temperature = ProbCalib(task="binary", method="temperature_scaling")
    temperature.fit(*calibration_data)
    temperature.plot().savefig(
        f"{OUT_DIR}/binary_mapping_temperature_scaling.png", dpi=DPI
    )


def multiclass_balanced():
    """Balanced 4-class overconfident model after temperature scaling."""
    predictions, labels = _multiclass_data([0.25] * 4, 3.0, 25_000, 12)
    calibration_data, (test_predictions, test_labels) = _calibration_test_split(
        predictions, labels
    )
    calib = ProbCalib(task="multiclass").fit(*calibration_data)
    calibrated = calib.predict(test_predictions)

    fig = plot_calibration_curve(test_labels, calibrated, n_bins=8)
    fig.savefig(f"{OUT_DIR}/multiclass_reliability.png", dpi=DPI)
    calib.plot().savefig(f"{OUT_DIR}/multiclass_mapping.png", dpi=DPI)


def multiclass_imbalanced():
    """Imbalanced 5-class model (55/20/12/8/5) after temperature scaling."""
    predictions, labels = _multiclass_data(_IMBALANCED_PRIORS, 2.6, 30_000, 13)
    calibration_data, (test_predictions, test_labels) = _calibration_test_split(
        predictions, labels
    )
    calib = ProbCalib(task="multiclass").fit(*calibration_data)

    calibrated = calib.predict(test_predictions)
    fig = plot_calibration_curve(test_labels, calibrated, n_bins=8)
    fig.savefig(f"{OUT_DIR}/multiclass_reliability_imbalanced.png", dpi=DPI)

    # pooled shared mapping: the observed bin points of the top-3 classes
    # by event rate (classes 0, 1, 2 here) overlay the shared curve
    shared = ProbCalib(task="multiclass", method="isotonic_linear")
    shared.fit(*calibration_data)
    shared.plot().savefig(f"{OUT_DIR}/multiclass_mapping_shared.png", dpi=DPI)


if __name__ == "__main__":
    binary_reliability()
    binary_before_after()
    binary_mappings()
    multiclass_balanced()
    multiclass_imbalanced()
    print("examples saved to", OUT_DIR)
