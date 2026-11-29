"""Bounded temperature selection shared by binary and multiclass scaling."""

import warnings

import numpy as np
from scipy.optimize import minimize_scalar


_LOG_T_BOUNDS = (np.log(1e-2), np.log(1e2))
_MIN_NLL_GAIN = 1e-6


def _fit_temperature(loss):
    """Return the selected temperature and the loss before and after scaling."""
    result = minimize_scalar(
        lambda log_temperature: loss(np.exp(log_temperature)),
        bounds=_LOG_T_BOUNDS,
        method="bounded",
        options={"xatol": 1e-8},
    )
    before = loss(1.0)
    temperature, after = 1.0, before
    if before - result.fun > _MIN_NLL_GAIN:
        temperature, after = float(np.exp(result.x)), result.fun
        lower, upper = _LOG_T_BOUNDS
        if min(result.x - lower, upper - result.x) < 1e-6:
            warnings.warn(
                f"the optimal temperature lies on the search boundary "
                f"[{np.exp(lower):g}, {np.exp(upper):g}]; the fitted value "
                f"{temperature:.4g} may be clipped",
                RuntimeWarning,
                stacklevel=3,
            )
    return temperature, before, after
