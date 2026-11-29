"""The main estimator: a facade over binary and multiclass calibrators."""

from __future__ import annotations

import json
import zipfile
import zlib
from inspect import signature
from time import perf_counter
from typing import Literal, Optional

import numpy as np

from ._calibrators.binary import (
    BINARY_METHODS,
    BinaryTemperatureScalingCalibrator,
    IsotonicCalibrator,
    IsotonicLinearCalibrator,
    SigmoidCalibrator,
)
from ._calibrators.multiclass import (
    MULTICLASS_METHODS,
    SharedIsotonicLinearCalibrator,
    SharedSigmoidCalibrator,
    TemperatureScalingCalibrator,
)
from ._plotting.mapping import _plot_fitted_mapping
from .base import BIN_POINTS, NotFittedError, check_verbose

#: method applied by default for each task
_DEFAULT_METHOD = {
    "binary": "isotonic_linear",
    "multiclass": "temperature_scaling",
}

_INNER_CALIBRATORS = {
    SharedSigmoidCalibrator: SigmoidCalibrator,
    SharedIsotonicLinearCalibrator: IsotonicLinearCalibrator,
}

_CORE_SHAPES = {
    SigmoidCalibrator: {"coef_": (), "intercept_": ()},
    IsotonicCalibrator: {"X_thresholds_": (None,), "y_thresholds_": (None,)},
    IsotonicLinearCalibrator: {
        "bin_edges_": (None,), "bin_slopes_": (None,), "bin_intercepts_": (None,),
    },
    BinaryTemperatureScalingCalibrator: {"temperature_": ()},
    TemperatureScalingCalibrator: {"temperature_": ()},
    SharedSigmoidCalibrator: {},
    SharedIsotonicLinearCalibrator: {},
}
_SCORE_SHAPES = {
    "score_min_": (), "score_max_": (), "score_q90_": (),
    "score_zoom_band_": (2,), "bin_points_": (2, BIN_POINTS),
}
_CLASS_SHAPES = {
    "prob_min_": (None,), "prob_max_": (None,), "prob_mean_": (None,),
    "class_rates_": (None,), "class_bins_": (None, 2, BIN_POINTS),
}

#: marker and version written into the meta entry of every saved model
_FORMAT_NAME = "calibration_proba"
_FORMAT_VERSION = 2


class ProbCalib:
    """Probability calibration with a scikit-learn style interface.

    Parameters
    ----------
    task : {"binary", "multiclass"}, default="binary"
        Kind of the underlying model.
    method : str, optional
        Calibration method. When omitted, the default depends on ``task``:
        ``"isotonic_linear"`` for binary models, ``"temperature_scaling"``
        for multiclass ones.

        For ``task="binary"``:

        - ``"isotonic_linear"`` — monotone piecewise-linear mapping whose
          bins are the blocks of an isotonic fit capped at ``max_bins``;
        - ``"sigmoid"`` — Platt scaling;
        - ``"isotonic"`` — isotonic regression;
        - ``"temperature_scaling"`` — single-temperature rescaling of binary log odds.

        For ``task="multiclass"``:

        - ``"temperature_scaling"`` — single-temperature softmax rescaling;
        - ``"sigmoid"`` — one sigmoid with a non-negative slope fitted on
          pooled per-class scores, applied to every class score and followed
          by row renormalization;
        - ``"isotonic_linear"`` — the same pooling with the monotone
          piecewise-linear mapping.

    max_bins : int, None or "auto", default="auto"
        ``isotonic_linear`` (both tasks) and ``isotonic`` only: cap on the
        number of blocks. ``"auto"`` uses 10 for multiclass
        ``isotonic_linear`` and no cap for the binary methods. ``None`` uses
        all blocks. With custom ``bins``, this parameter is ignored.
    merge_rule : {"ward", "count"}, default="ward"
        ``isotonic_linear`` (both tasks) and ``isotonic`` only: rule
        choosing which blocks to merge when ``max_bins`` is exceeded —
        ``"ward"`` fuses the pair with the smallest increase of the
        weighted squared error, ``"count"`` fuses the block with the fewest
        observations into its lighter neighbour.
    alpha : float, default=0.4
        ``isotonic_linear`` (both tasks) only: weight of the L1 part of the
        gap objective (mean of the discontinuity gaps).
    beta : float, default=0.6
        ``isotonic_linear`` (both tasks) only: weight of the L2 part of the
        gap objective (mean of the squared gaps); ``beta=0`` switches to a
        pure linear program.
    l2 : float, default=1e-6
        ``sigmoid`` (both tasks) only: strength of the L2 penalty on the
        sigmoid slope (``0.5 * l2 * k ** 2`` added to the mean log-loss).
        Keeps the slope bounded when the classes are separable; ``l2=0``
        recovers the unpenalized fit.
    verbose : {0, 1, 2}, default=0
        Progress reporting to stdout: 0 is silent, 1 prints the key fit
        milestones (task, method, data shape, timing, fitted summary) and
        save/load events, 2 additionally prints data statistics and
        optimization detail (bin counts, solver, gaps, log-losses).
    smooth_targets : bool, default=True
        ``sigmoid`` (both tasks) only: apply Platt target smoothing.
        False uses the original 0/1 labels.
    calibrate_logits : bool, default=True
        Binary ``sigmoid`` only: fit on the log odds of the input probabilities.
        False fits the sigmoid on the probabilities directly.
    bins : array-like or None, default=None
        Initial interval edges for binary ``isotonic`` and ``isotonic_linear``.
        Edges must be strictly increasing, in [0, 1], and cover the training
        scores. Intervals include their right edge and the first interval also
        includes its left edge. Empty intervals are skipped.

    Examples
    --------
    >>> calib = ProbCalib(task="binary")
    >>> calibrated = calib.fit(y_pred, y_true).predict(y_pred)
    """

    def __init__(
        self,
        task: str = "binary",
        method: Optional[str] = None,
        max_bins: int | None | Literal["auto"] = "auto",
        merge_rule: str = "ward",
        alpha: float = 0.4,
        beta: float = 0.6,
        l2: float = 1e-6,
        verbose: int = 0,
        *,
        smooth_targets: bool = True,
        calibrate_logits: bool = True,
        bins=None,
    ):
        self.task = task
        self.method = method
        self.max_bins = max_bins
        self.merge_rule = merge_rule
        self.alpha = alpha
        self.beta = beta
        self.l2 = l2
        self.verbose = check_verbose(verbose)
        self.smooth_targets = smooth_targets
        self.calibrate_logits = calibrate_logits
        self.bins = bins
        calibrator = self._new_calibrator()  # Validate constructor parameters.
        if bins is not None:
            self.bins = calibrator.bins
        if self.method is None:
            self.method = _DEFAULT_METHOD[self.task]
        self.calibrator_ = None

    # ------------------------------------------------------------------ fit
    def fit(self, y_pred, y_true):
        """Fit the calibration mapping on raw scores and true targets.

        Parameters
        ----------
        y_pred : array-like
            Model scores in [0, 1] with shape ``(n_samples,)`` for
            ``task="binary"`` or ``(n_samples, n_classes)`` for
            ``task="multiclass"``.
        y_true : array-like
            Targets: zeros and ones for the binary task, integer labels (or a
            one-hot matrix) for the multiclass task.

        Returns
        -------
        self : ProbCalib
            The fitted estimator.
        """
        calibrator = self._new_calibrator()
        params = self._snapshot_params(calibrator)
        self._log(
            1,
            f"fit: task={self.task!r}, method={self.method!r}, "
            f"y_pred shape {np.asarray(y_pred).shape}",
        )
        started = perf_counter()
        calibrator.fit(y_pred, y_true)
        self._fitted_params = params
        self.calibrator_ = calibrator
        self._log(1, f"fitted in {perf_counter() - started:.2f} s")
        return self

    # --------------------------------------------------------------- predict
    def predict(self, y_pred):
        """Return calibrated probabilities for input scores in [0, 1]."""
        if self.calibrator_ is None:
            raise NotFittedError(
                f"{type(self).__name__} is not fitted yet: call "
                f"fit(y_pred, y_true) before predict()."
            )
        return self.calibrator_.predict(y_pred)

    # ------------------------------------------------------------------ plot
    def plot(self, n_points: int = 1000, zoom_inset="auto"):
        """Visualize the fitted calibration mapping and observed bin points.

        Parameters
        ----------
        n_points : int, default=1000
            Grid size the mapping curve is drawn on.
        zoom_inset : {"auto", True, False}, default="auto"
            Zoom-inset over the dense training-score region. ``"auto"``
            adds it only when the tightest band holding 90% of the
            training scores spans under 30% of the score axis. ``True``
            also tries the training minimum-to-90th-percentile range if
            no automatic inset is available. ``False`` disables the inset.

        The mapping is drawn on a dense grid of ``n_points`` over the
        training score range — from the smallest to the largest raw score
        seen in ``fit``. A binary model has one mapping curve. For
        multiclass temperature scaling, each class gets its own panel and
        the overview overlays all class slices. In each slice the class
        probability varies from its observed minimum to its maximum while
        the remaining mass follows the training class means. The pooled
        methods (``sigmoid``, ``isotonic_linear``) fit one function across
        all classes. Their figure shows its output before normalization.

        A truly squeezed score distribution additionally gets a zoom inset:
        the dense band is framed on the main axes and shown magnified in a
        separate box (see the ``zoom_inset`` parameter).

        The binary mapping — and the shared pooled mapping of the multiclass
        pooled methods — also shows the observed calibration points from the
        training data: per-quantile-bin mean scores versus target rates,
        drawn as diamonds (amber for binary, class colors for the shared
        multiclass figure, which highlights the top-3 classes by event
        rate). The temperature-scaling overview shows the same top-3 class
        points, and the per-class slice panels draw their own class's points.

        Returns
        -------
        matplotlib.figure.Figure
        """
        if self.calibrator_ is None:
            raise NotFittedError(
                f"{type(self).__name__} is not fitted yet: call "
                f"fit(y_pred, y_true) before plot()."
            )
        return _plot_fitted_mapping(
            self.calibrator_, n_points=n_points, zoom_inset=zoom_inset
        )

    # ----------------------------------------------------------- persistence
    def save_model(self, path) -> None:
        """Save the fitted model to a compact ``.npz`` archive.

        The archive is a zip of one ``.npy`` entry per fitted coefficient
        (scalars stored as 0-d arrays) plus a ``meta.json`` entry holding
        the constructor parameters — collected automatically from the
        ``__init__`` signature at fit time — and the archive layout.
        A nested calibrator (the shared binary
        mapping of the pooled multiclass methods) travels with its full
        state under a ``calibrator__/`` prefix. The file contains plain
        arrays only and reads back with ``numpy.load(path)`` in any
        environment, without this library and without executing code.

        Parameters
        ----------
        path : str or Path
            Destination file, created or overwritten at exactly this name.

        Raises
        ------
        NotFittedError
            If the model has not been fitted yet.
        """
        if self.calibrator_ is None:
            raise NotFittedError(
                f"{type(self).__name__} is not fitted yet: call "
                f"fit(y_pred, y_true) before save_model()."
            )
        calibrator = self.calibrator_
        entries, names = _flatten_state(calibrator)
        nested = {}
        if type(calibrator) in _INNER_CALIBRATORS:
            inner = calibrator.calibrator_
            inner_entries, inner_names = _flatten_state(inner, prefix="calibrator__/")
            entries.update(inner_entries)
            nested = {"class": type(inner).__name__, "state": inner_names}
        meta = {
            "format": _FORMAT_NAME,
            "format_version": _FORMAT_VERSION,
            "calibrator": type(calibrator).__name__,
            "params": self._fitted_params,
            "coefficients": names,
            "nested": nested,
        }
        entries["meta.json"] = np.array(json.dumps(meta, indent=2))
        with open(path, "wb") as stream:
            np.savez_compressed(stream, **entries)
        self._log(1, f"model saved to {path}")

    @classmethod
    def load_model(cls, path) -> "ProbCalib":
        """Restore a model written by :meth:`save_model` in the current format.

        The stored parameters are replayed through the constructor and the
        saved coefficients are attached to a fresh instance of the inner
        calibrator, so the returned instance is ready for ``predict`` and
        ``plot`` without re-training. Arrays are read with
        ``allow_pickle=False``: a model file carries data only.

        Parameters
        ----------
        path : str or Path
            File written by :meth:`save_model`.

        Returns
        -------
        ProbCalib
            The restored, fitted estimator.

        Raises
        ------
        ValueError
            If the file has an invalid format, an unsupported version,
            or fitted state incompatible with the stored calibrator.
        """
        try:
            archive = np.load(path, allow_pickle=False)
            if isinstance(archive, np.ndarray):
                raise ValueError(f"{path!r} must be an .npz model archive")
            with archive:
                model = cls._restore_model(archive)
        except (
            OSError, EOFError, KeyError, TypeError, zipfile.BadZipFile, zlib.error,
        ) as error:
            raise ValueError(
                f"invalid calibration_proba model file {path!r}: {error}"
            ) from error
        model._log(1, f"model loaded from {path}")
        return model

    @classmethod
    def _restore_model(cls, archive):
        header = archive["meta.json"]
        if (
            not isinstance(header, np.ndarray)
            or header.shape != ()
            or header.dtype.kind != "U"
        ):
            raise ValueError("model file must contain a scalar JSON header")
        meta = json.loads(header.item())
        if not isinstance(meta, dict) or meta.get("format") != _FORMAT_NAME:
            raise ValueError("not a calibration_proba model file")
        version = meta.get("format_version")
        if type(version) is not int or version != _FORMAT_VERSION:
            raise ValueError(
                f"unsupported model file format version {version!r}, "
                f"expected {_FORMAT_VERSION}"
            )
        params = meta["params"]
        if not isinstance(params, dict) or params.keys() != set(_param_names(cls)):
            raise ValueError("model parameters must match the current constructor")
        model = cls(**params)
        calibrator = model._new_calibrator()
        expected = type(calibrator).__name__
        if meta.get("calibrator") != expected:
            raise ValueError(
                f"the file was written for calibrator "
                f"{meta.get('calibrator')!r}, but the stored parameters "
                f"build {expected!r}"
            )
        calibrator = _restore_state(calibrator, "", archive, meta["coefficients"])
        nested = meta["nested"]
        if not isinstance(nested, dict):
            raise ValueError("model nested state must be a dictionary")
        inner_type = _INNER_CALIBRATORS.get(type(calibrator))
        if inner_type is not None:
            if nested.keys() != {"class", "state"} or nested["class"] != inner_type.__name__:
                raise ValueError(f"model file must contain a nested {inner_type.__name__}")
            calibrator.calibrator_ = _restore_state(
                inner_type(), "calibrator__/", archive, nested["state"]
            )
        elif nested:
            raise ValueError("model file contains an unexpected nested calibrator")
        model._fitted_params = model._snapshot_params(calibrator)
        model.calibrator_ = calibrator
        return model

    def _log(self, level: int, message: str) -> None:
        """Print ``message`` to stdout when ``verbose`` reaches ``level``.

        Mirrors :meth:`BaseCalibrator._log`; ``ProbCalib`` deliberately is
        not a calibrator itself, so the helper is duplicated here to keep
        all progress output uniform.
        """
        if self.verbose >= level:
            print(f"[{type(self).__name__}] {message}")

    def __repr__(self) -> str:
        return (
            f"{type(self).__name__}(task={self.task!r}, method={self.method!r}, "
            f"max_bins={self.max_bins!r}, merge_rule={self.merge_rule!r}, "
            f"alpha={self.alpha}, beta={self.beta}, l2={self.l2}, "
            f"verbose={self.verbose}, smooth_targets={self.smooth_targets!r}, "
            f"calibrate_logits={self.calibrate_logits!r}, "
            f"bins={_jsonable(self.bins)!r})"
        )

    def _snapshot_params(self, calibrator):
        params = {name: _jsonable(getattr(self, name)) for name in _param_names(type(self))}
        params["bins"] = _jsonable(getattr(calibrator, "bins", None))
        return params

    def _new_calibrator(self):
        if self.task not in ("binary", "multiclass"):
            raise ValueError(
                f"task must be 'binary' or 'multiclass', got {self.task!r}"
            )
        method = _DEFAULT_METHOD[self.task] if self.method is None else self.method
        if self.task == "binary":
            methods, factory = BINARY_METHODS, self._build_binary
            options = {"calibrate_logits": self.calibrate_logits, "bins": self.bins}
        else:
            methods, factory = MULTICLASS_METHODS, self._build_multiclass
            options = {}
        if method not in methods:
            raise ValueError(
                f"unknown {self.task} method {method!r}, expected one of {sorted(methods)}"
            )
        if self.bins is not None and (
            self.task != "binary" or method not in ("isotonic", "isotonic_linear")
        ):
            raise ValueError("bins is supported only for binary isotonic and isotonic_linear")
        max_bins = self.max_bins
        if isinstance(max_bins, str) and max_bins == "auto":
            max_bins = 10 if self.task == "multiclass" and method == "isotonic_linear" else None
        return factory(
            method, max_bins, self.merge_rule, self.alpha, self.beta,
            self.l2, self.smooth_targets, self.verbose, **options,
        )

    @staticmethod
    def _build_binary(
        method, max_bins, merge_rule, alpha, beta, l2, smooth_targets, verbose,
        *, calibrate_logits, bins,
    ):
        if method == "isotonic_linear":
            return IsotonicLinearCalibrator(
                max_bins=max_bins, merge_rule=merge_rule, alpha=alpha,
                beta=beta, verbose=verbose, bins=bins,
            )
        if method == "sigmoid":
            return SigmoidCalibrator(
                l2=l2, verbose=verbose, smooth_targets=smooth_targets,
                calibrate_logits=calibrate_logits,
            )
        if method == "isotonic":
            return IsotonicCalibrator(
                max_bins=max_bins, merge_rule=merge_rule,
                verbose=verbose, bins=bins,
            )
        if method == "temperature_scaling":
            return BinaryTemperatureScalingCalibrator(verbose=verbose)
        raise ValueError(f"unknown binary method {method!r}")  # pragma: no cover

    @staticmethod
    def _build_multiclass(method, max_bins, merge_rule, alpha, beta, l2, smooth_targets, verbose):
        if method == "temperature_scaling":
            return TemperatureScalingCalibrator(verbose=verbose)
        if method == "sigmoid":
            return SharedSigmoidCalibrator(l2=l2, verbose=verbose, smooth_targets=smooth_targets)
        if method == "isotonic_linear":
            return SharedIsotonicLinearCalibrator(
                max_bins=max_bins, merge_rule=merge_rule, alpha=alpha,
                beta=beta, verbose=verbose,
            )
        raise ValueError(f"unknown multiclass method {method!r}")  # pragma: no cover


def _param_names(cls) -> tuple:
    """Constructor parameter names in declaration order."""
    return tuple(signature(cls.__init__).parameters)[1:]


def _nested_param_names(cls):
    """Keep custom bins out of the pooled multiclass model state."""
    return tuple(name for name in _param_names(cls) if name != "bins")


def _jsonable(value):
    """Make a constructor parameter JSON-safe for the meta entry."""
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.bool_, np.integer, np.floating)):
        return value.item()
    return value


def _fitted_shapes(kind):
    """Required fitted arrays in the current model format."""
    if kind is TemperatureScalingCalibrator or kind in _INNER_CALIBRATORS:
        return {**_CORE_SHAPES[kind], **_CLASS_SHAPES}
    return {**_CORE_SHAPES[kind], **_SCORE_SHAPES}


def _flatten_state(calibrator, prefix=""):
    """Save fitted arrays and the constructor parameters of a nested model."""
    kind = type(calibrator)
    names = list(_fitted_shapes(kind))
    if prefix:
        names.extend(_nested_param_names(kind))
    entries = {}
    for name in names:
        value = getattr(calibrator, name)
        # Store an unlimited nested max_bins without an object array.
        entries[prefix + name] = np.asarray("null" if value is None else value)
    return entries, names


def _restore_state(calibrator, prefix, archive, names):
    """Validate the named arrays and restore the calibrator from them."""
    kind = type(calibrator)
    parameter_names = _nested_param_names(kind) if prefix else ()
    shapes = {**_fitted_shapes(kind), **dict.fromkeys(parameter_names, ())}
    if not isinstance(names, list) or not all(isinstance(name, str) for name in names):
        raise ValueError("model state must list array names")
    if len(names) != len(set(names)):
        raise ValueError("model state contains duplicate array names")
    missing = shapes.keys() - set(names)
    if missing:
        raise ValueError(f"model state is missing {sorted(prefix + name for name in missing)}")

    state, params = {}, {}
    for name in names:
        key = prefix + name
        if name not in shapes:
            raise ValueError(f"unexpected model state entry {key!r}")
        if key not in archive.files:
            raise ValueError(f"model file is missing the {key!r} entry")
        value = archive[key]
        shape = shapes[name]
        if (
            not isinstance(value, np.ndarray)
            or value.ndim != len(shape)
            or any(
                size is not None and actual != size
                for actual, size in zip(value.shape, shape)
            )
        ):
            raise ValueError(f"model entry {key!r} must have shape {shape}")
        if name in parameter_names:
            params[name] = value.item()
            if name == "max_bins" and params[name] == "null":
                params[name] = None
            continue
        if value.dtype.kind not in "biuf" or np.isinf(value).any():
            raise ValueError(f"model entry {key!r} must contain real numeric values")
        if (
            name not in ("score_zoom_band_", "bin_points_", "class_bins_")
            and np.isnan(value).any()
        ):
            raise ValueError(f"model entry {key!r} must contain finite values")
        state[name] = value.item() if value.ndim == 0 else value

    _validate_state_sizes(state)
    if params:
        calibrator = kind(**params)
    vars(calibrator).update(state)
    return calibrator


def _validate_state_sizes(state):
    """Check relationships between fitted arrays."""
    if "bin_edges_" in state:
        n_bins = state["bin_edges_"].size + 1
        if state["bin_slopes_"].size != n_bins or state["bin_intercepts_"].size != n_bins:
            raise ValueError("model bin slopes and intercepts must match the number of bins")
    if "X_thresholds_" in state:
        n_thresholds = state["X_thresholds_"].size
        if not n_thresholds or state["y_thresholds_"].size != n_thresholds:
            raise ValueError("model X and y thresholds must have matching nonzero lengths")
    if "prob_mean_" in state:
        n_classes = state["prob_mean_"].size
        if n_classes < 2:
            raise ValueError("model state must describe at least two classes")
        for name in ("prob_min_", "prob_max_", "class_rates_", "class_bins_"):
            if state[name].shape[0] != n_classes:
                raise ValueError(f"model entry {name!r} must match the number of classes")
    if "temperature_" in state and state["temperature_"] <= 0:
        raise ValueError("model temperature must be positive")
