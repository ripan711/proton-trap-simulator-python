"""Small numerical compatibility helpers used across supported NumPy versions."""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np


def trapezoid(y: Any, x: Any = None, dx: float = 1.0, axis: int = -1) -> Any:
    """Integrate with the composite trapezoidal rule on NumPy 1.26 and 2.x.

    NumPy 2.0 introduced :func:`numpy.trapezoid`; NumPy 1.26 provides the
    equivalent :func:`numpy.trapz`.  Selecting the available implementation at
    call time keeps scientific results unchanged while allowing the BL2 project
    to run in older Python 3.12/Anaconda environments.
    """
    modern = getattr(np, "trapezoid", None)
    if modern is not None:
        return modern(y, x=x, dx=dx, axis=axis)
    legacy = getattr(np, "trapz", None)
    if legacy is not None:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            return legacy(y, x=x, dx=dx, axis=axis)

    # NumPy 2.5 removed the deprecated ``trapz`` alias. This final branch also
    # keeps the compatibility test meaningful when ``trapezoid`` is deliberately
    # hidden to emulate an older installation.
    values = np.asarray(y)
    if values.shape[axis] < 2:
        return np.sum(values, axis=axis) * 0.0
    left = [slice(None)] * values.ndim
    right = [slice(None)] * values.ndim
    left[axis] = slice(None, -1)
    right[axis] = slice(1, None)
    pair_mean = 0.5 * (values[tuple(left)] + values[tuple(right)])
    if x is None:
        widths: Any = dx
    else:
        coordinates = np.asarray(x)
        if coordinates.ndim == 1:
            widths = np.diff(coordinates)
            reshape = [1] * values.ndim
            reshape[axis] = widths.size
            widths = widths.reshape(reshape)
        else:
            widths = np.diff(coordinates, axis=axis)
    return np.sum(pair_mean * widths, axis=axis)
