import numpy as np
import pytest

from bl2_trap.numerics import trapezoid


def test_trapezoid_matches_expected_area() -> None:
    x = np.array([0.0, 1.0, 2.0])
    y = np.array([0.0, 1.0, 2.0])
    assert float(trapezoid(y, x)) == pytest.approx(2.0)


def test_trapezoid_falls_back_when_numpy_trapezoid_is_unavailable(monkeypatch) -> None:
    # Emulate NumPy 1.26, which exposes np.trapz but not np.trapezoid.
    monkeypatch.delattr(np, "trapezoid", raising=False)
    x = np.array([0.0, 1.0, 2.0])
    y = np.array([0.0, 1.0, 2.0])
    assert float(trapezoid(y, x)) == pytest.approx(2.0)
