"""Multiclass calibration methods used by the public estimator."""

from .shared import SharedIsotonicLinearCalibrator, SharedSigmoidCalibrator
from .temperature import TemperatureScalingCalibrator

# Available multiclass methods by name
MULTICLASS_METHODS = {
    "temperature_scaling": TemperatureScalingCalibrator,
    "sigmoid": SharedSigmoidCalibrator,
    "isotonic_linear": SharedIsotonicLinearCalibrator,
}
