"""Calibration of predicted probabilities for binary and multiclass models."""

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
from ._plotting.reliability import plot_calibration_curve
from .base import BaseCalibrator, NotFittedError
from .prob_calib import ProbCalib

__version__ = "0.1.1"

__all__ = [
    "ProbCalib",
    "plot_calibration_curve",
    "BaseCalibrator",
    "NotFittedError",
    "IsotonicLinearCalibrator",
    "SigmoidCalibrator",
    "IsotonicCalibrator",
    "BinaryTemperatureScalingCalibrator",
    "TemperatureScalingCalibrator",
    "SharedSigmoidCalibrator",
    "SharedIsotonicLinearCalibrator",
    "BINARY_METHODS",
    "MULTICLASS_METHODS",
    "__version__",
]
