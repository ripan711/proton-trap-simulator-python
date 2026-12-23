"""Correction-factor calculations and uncertainty propagation."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True, slots=True)
class CorrectionFactor:
    central_electrodes: int
    value: float
    uncertainty: float


def trapped_fraction(trapped: np.ndarray, vertices: np.ndarray) -> np.ndarray:
    trapped = np.asarray(trapped, dtype=float)
    vertices = np.asarray(vertices, dtype=float)
    if (
        trapped.shape != vertices.shape
        or not np.isfinite(trapped).all()
        or not np.isfinite(vertices).all()
        or np.any(vertices <= 0)
        or np.any(trapped < 0)
        or np.any(trapped > vertices)
    ):
        raise ValueError("invalid trapped/vertices arrays")
    return trapped / vertices


def correction_factor(
    ideal_trapped: np.ndarray,
    ideal_vertices: np.ndarray,
    realistic_trapped: np.ndarray,
    realistic_vertices: np.ndarray,
) -> np.ndarray:
    ideal = trapped_fraction(ideal_trapped, ideal_vertices)
    realistic = trapped_fraction(realistic_trapped, realistic_vertices)
    if ideal.shape != realistic.shape or np.any(ideal <= 0) or np.any(realistic <= 0):
        raise ValueError("fractions must be positive with matching shapes")
    return ideal / realistic


def binomial_fraction_uncertainty(trapped: np.ndarray, vertices: np.ndarray) -> np.ndarray:
    p = trapped_fraction(trapped, vertices)
    return np.sqrt(p * (1.0 - p) / np.asarray(vertices, dtype=float))


def source_fraction_uncertainty(trapped: np.ndarray, vertices: np.ndarray) -> np.ndarray:
    """Return the trapped-fraction uncertainty used by the supplied Historical source.

    The procedure treats the trapped count as Poisson distributed and writes
    ``sigma_p = sqrt(T) / N`` for ``p = T/N``.
    """
    trapped_values = np.asarray(trapped, dtype=float)
    vertex_values = np.asarray(vertices, dtype=float)
    trapped_fraction(trapped_values, vertex_values)
    return np.sqrt(trapped_values) / vertex_values


def fixed_vertex_fraction_uncertainty(trapped: np.ndarray, vertices: np.ndarray) -> np.ndarray:
    """Binomial standard error for a run with a fixed number of vertices."""
    return binomial_fraction_uncertainty(trapped, vertices)


def fixed_trapped_fraction_uncertainty(trapped: np.ndarray, vertices: np.ndarray) -> np.ndarray:
    """Delta-method standard error for fixed-success sampling.

    If a run stops after ``T`` trapped protons and requires ``N`` decay vertices,
    ``p_hat=T/N`` and ``Var(p_hat) ~= p_hat**2*(1-p_hat)/T``. This differs from
    the historical ``sqrt(T)/N`` reporting convention by ``sqrt(1-p_hat)``.
    """
    trapped_values = np.asarray(trapped, dtype=float)
    vertex_values = np.asarray(vertices, dtype=float)
    fraction = trapped_fraction(trapped_values, vertex_values)
    if np.any(trapped_values <= 0):
        raise ValueError("fixed-trapped uncertainty requires positive trapped counts")
    return fraction * np.sqrt(np.clip(1.0 - fraction, 0.0, None) / trapped_values)


def fraction_ratio_uncertainty(
    ideal_trapped: np.ndarray,
    ideal_vertices: np.ndarray,
    realistic_trapped: np.ndarray,
    realistic_vertices: np.ndarray,
    *,
    stopping_rule: str = "fixed_vertices",
) -> np.ndarray:
    """Independent-run delta uncertainty for a ratio of trapped fractions.

    Historical dissertation-table arithmetic remains available through
    :func:`poisson_count_ratio_uncertainty`. This function is used for newly
    generated results and matches the declared Monte Carlo stopping rule.
    """
    arrays = [
        np.asarray(ideal_trapped, dtype=float),
        np.asarray(ideal_vertices, dtype=float),
        np.asarray(realistic_trapped, dtype=float),
        np.asarray(realistic_vertices, dtype=float),
    ]
    if len({values.shape for values in arrays}) != 1:
        raise ValueError("all count arrays must have the same shape")
    ideal_fraction = trapped_fraction(arrays[0], arrays[1])
    realistic_fraction = trapped_fraction(arrays[2], arrays[3])
    if np.any(ideal_fraction <= 0) or np.any(realistic_fraction <= 0):
        raise ValueError("both trapped fractions must be positive")
    if stopping_rule == "fixed_vertices":
        ideal_sigma = fixed_vertex_fraction_uncertainty(arrays[0], arrays[1])
        realistic_sigma = fixed_vertex_fraction_uncertainty(arrays[2], arrays[3])
    elif stopping_rule == "fixed_trapped_count":
        ideal_sigma = fixed_trapped_fraction_uncertainty(arrays[0], arrays[1])
        realistic_sigma = fixed_trapped_fraction_uncertainty(arrays[2], arrays[3])
    else:
        raise ValueError(f"unknown stopping rule: {stopping_rule}")
    return ratio_uncertainty(
        ideal_fraction,
        ideal_sigma,
        realistic_fraction,
        realistic_sigma,
    )


def paired_fraction_ratio_uncertainty(
    ideal_trapped: np.ndarray,
    realistic_trapped: np.ndarray,
) -> float:
    """Delta-method uncertainty for a ratio from paired Bernoulli outcomes.

    Both arrays must describe the same generated vertices in the same order.
    This accounts for the covariance introduced by common random numbers; it is
    the appropriate calculation when a scan deliberately reuses an event stream.
    """
    ideal = np.asarray(ideal_trapped, dtype=float)
    realistic = np.asarray(realistic_trapped, dtype=float)
    if ideal.shape != realistic.shape or ideal.ndim != 1 or ideal.size < 2:
        raise ValueError("paired outcomes must be matching one-dimensional arrays of length >= 2")
    if np.any(~np.isin(ideal, (0.0, 1.0))) or np.any(~np.isin(realistic, (0.0, 1.0))):
        raise ValueError("paired outcomes must contain only zeros and ones")
    p_ideal = float(ideal.mean())
    p_realistic = float(realistic.mean())
    if p_ideal <= 0.0 or p_realistic <= 0.0:
        raise ValueError("both paired trapped fractions must be positive")
    influence = (p_ideal / p_realistic) * (ideal / p_ideal - realistic / p_realistic)
    return float(influence.std(ddof=1) / np.sqrt(ideal.size))


def ratio_uncertainty(
    numerator: np.ndarray,
    numerator_uncertainty: np.ndarray,
    denominator: np.ndarray,
    denominator_uncertainty: np.ndarray,
) -> np.ndarray:
    a, sa, b, sb = [
        np.asarray(x, dtype=float)
        for x in (numerator, numerator_uncertainty, denominator, denominator_uncertainty)
    ]
    if (
        not all(np.isfinite(x).all() for x in (a, sa, b, sb))
        or np.any(b == 0)
        or np.any(sa < 0)
        or np.any(sb < 0)
    ):
        raise ValueError("Check denominator, finite values and standard errors")
    return np.hypot(sa / b, a * sb / b**2)


def poisson_count_ratio_uncertainty(
    ideal_trapped: np.ndarray,
    ideal_vertices: np.ndarray,
    realistic_trapped: np.ndarray,
    realistic_vertices: np.ndarray,
) -> np.ndarray:
    """Propagate independent Poisson count uncertainties into a correction factor.

    For ``C = (T_i/N_i)/(T_r/N_r)``, independent Poisson counting gives
    ``sigma_C = C*sqrt(1/T_i + 1/N_i + 1/T_r + 1/N_r)``. This convention
    reproduces the statistical uncertainties printed in the dissertation tables.
    """
    arrays = [
        np.asarray(ideal_trapped, dtype=float),
        np.asarray(ideal_vertices, dtype=float),
        np.asarray(realistic_trapped, dtype=float),
        np.asarray(realistic_vertices, dtype=float),
    ]
    if any(np.any(values <= 0) for values in arrays):
        raise ValueError("all count arrays must be strictly positive")
    if len({values.shape for values in arrays}) != 1:
        raise ValueError("all count arrays must have the same shape")
    factor = correction_factor(*arrays)
    relative_variance = sum(1.0 / values for values in arrays)
    return factor * np.sqrt(relative_variance)
