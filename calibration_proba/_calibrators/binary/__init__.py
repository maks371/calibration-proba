"""Binary calibration methods used by the public estimator."""

from .isotonic import IsotonicCalibrator
from .isotonic_linear import IsotonicLinearCalibrator
from .sigmoid import SigmoidCalibrator
from .temperature import BinaryTemperatureScalingCalibrator


#: available binary calibration methods: name -> calibrator class
BINARY_METHODS = {
    "isotonic_linear": IsotonicLinearCalibrator,
    "sigmoid": SigmoidCalibrator,
    "isotonic": IsotonicCalibrator,
    "temperature_scaling": BinaryTemperatureScalingCalibrator,
}
