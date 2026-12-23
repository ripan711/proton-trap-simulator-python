"""Neutron-decay proton recoil spectrum and reproducible sampling."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.integrate import cumulative_trapezoid

from .constants import PHYSICAL_CONSTANTS, PhysicalConstants
from .numerics import trapezoid


@dataclass(frozen=True, slots=True)
class RecoilSpectrum:
    energy_ev: np.ndarray
    pdf_per_ev: np.ndarray
    cdf: np.ndarray
    endpoint_ev: float
    peak_energy_ev: float


@dataclass(frozen=True, slots=True)
class HistoricalSourceRecoilConstants:
    neutron_mass_mev: float = 939.5654205
    proton_mass_mev: float = 938.27208816
    electron_mass_mev: float = 0.51099895
    fermi_constant_mev_minus_2: float = 1.1664e-11
    v_ud: float = 0.97370
    axial_vector_ratio: float = -1.2754
    endpoint_ev: float = 751.0


HISTORICAL_SOURCE_RECOIL_CONSTANTS = HistoricalSourceRecoilConstants()


def historical_source_energy_grid_ev(
    n_points: int = 751_000,
    *,
    bin_width_ev: float = 0.001,
) -> np.ndarray:
    """Reproduce the IPF's recursive `T=(T+i*dT)*1e-6` grid.

    In the procedure, `T` is stored in MeV after each iteration while `i*dT`
    is numerically in eV before multiplying by 1e-6. The resulting difference
    from an exact 0.001 eV grid is below 0.001 eV but is preserved here for
    source-level comparison.
    """
    if n_points < 1 or bin_width_ev <= 0:
        raise ValueError("n_points and bin_width_ev must be positive")
    result = np.empty(n_points, dtype=float)
    previous_mev = 0.0
    for index in range(n_points):
        current_mev = (previous_mev + index * bin_width_ev) * 1e-6
        result[index] = current_mev / 1e-6
        previous_mev = current_mev
    return result


def historical_source_nachtmann_shape(
    kinetic_energy_ev: np.ndarray | float,
    *,
    constants: HistoricalSourceRecoilConstants = HISTORICAL_SOURCE_RECOIL_CONSTANTS,
) -> np.ndarray | float:
    """Evaluate the factorized equation implemented in the supplied IPF.

    This is preserved separately from `nachtmann_shape`, which is the validated
    scientific baseline. The overall normalization is immaterial for sampling.
    """
    t_ev = np.asarray(kinetic_energy_ev, dtype=float)
    scalar = t_ev.ndim == 0
    t_mev = t_ev * 1e-6
    delta = constants.neutron_mass_mev - constants.proton_mass_mev
    sigma_big = constants.neutron_mass_mev + constants.proton_mass_mev
    delta_small = delta / sigma_big
    x = constants.electron_mass_mev / delta
    gv = constants.fermi_constant_mev_minus_2 * constants.v_ud
    sigma = 1.0 - (2.0 * constants.neutron_mass_mev * t_mev) / (delta * delta)
    with np.errstate(invalid="ignore", divide="ignore"):
        t1 = (
            (sigma_big * delta**3 * gv**2)
            / (2.0**5 * np.pi**3 * (1.0 + 2.0 * delta_small))
            * ((sigma - x**2) / sigma) ** 2
            * np.sqrt(np.clip(1.0 - sigma, 0.0, None))
        )
        common = ((sigma - x**2) / sigma) * (1.0 - sigma) * 2.0 / 3.0
        t2 = (
            (1.0 + x**2 / sigma - sigma) * 2.0
            - common
            + constants.axial_vector_ratio**2 * ((1.0 + x**2 / sigma + sigma) * 2.0 - common)
        )
        shape = t1 * t2
    valid = (t_ev >= 0.0) & (t_ev < constants.endpoint_ev) & np.isfinite(shape)
    result = np.where(valid, np.clip(shape, 0.0, None), 0.0)
    return float(result) if scalar else result


def build_historical_source_recoil_spectrum(
    n_points: int = 751_000,
    *,
    constants: HistoricalSourceRecoilConstants = HISTORICAL_SOURCE_RECOIL_CONSTANTS,
) -> RecoilSpectrum:
    """Build a normalized grid matching the IPF's 0.001 eV binning."""
    if n_points < 1001:
        raise ValueError("n_points must be at least 1001")
    energy = historical_source_energy_grid_ev(
        n_points, bin_width_ev=constants.endpoint_ev / n_points
    )
    shape = np.asarray(historical_source_nachtmann_shape(energy, constants=constants))
    shape[0] = 0.0
    normalization = float(trapezoid(shape, energy))
    if normalization <= 0 or not np.isfinite(normalization):
        raise RuntimeError("failed to normalize Historical-source recoil spectrum")
    pdf = shape / normalization
    cdf = np.concatenate(([0.0], cumulative_trapezoid(pdf, energy)))
    cdf /= cdf[-1]
    cdf[-1] = 1.0
    peak = float(energy[int(np.argmax(pdf))])
    return RecoilSpectrum(energy, pdf, cdf, constants.endpoint_ev, peak)


def build_dissertation_recoil_spectrum(
    n_points: int = 751_001,
    *,
    constants: HistoricalSourceRecoilConstants = HISTORICAL_SOURCE_RECOIL_CONSTANTS,
) -> RecoilSpectrum:
    """Build the Chapter 5 Eq. 5.18 spectrum on an explicit energy grid.

    This uses the factorized Nachtmann expression printed in the dissertation,
    a non-recursive 0--751 eV coordinate, and exact zero values at both endpoints.
    The historical procedure's mixed-unit recursive coordinate remains available
    through :func:`build_historical_source_recoil_spectrum` for source auditing only.
    """
    if n_points < 1001:
        raise ValueError("n_points must be at least 1001")
    energy = np.linspace(0.0, constants.endpoint_ev, n_points)
    shape = np.asarray(historical_source_nachtmann_shape(energy, constants=constants))
    shape[0] = 0.0
    shape[-1] = 0.0
    normalization = float(trapezoid(shape, energy))
    if normalization <= 0 or not np.isfinite(normalization):
        raise RuntimeError("failed to normalize dissertation recoil spectrum")
    pdf = shape / normalization
    cdf = np.concatenate(([0.0], cumulative_trapezoid(pdf, energy)))
    cdf /= cdf[-1]
    cdf[-1] = 1.0
    peak = float(energy[int(np.argmax(pdf))])
    return RecoilSpectrum(energy, pdf, cdf, constants.endpoint_ev, peak)


def sample_isotropic_velocity_relativistic(
    kinetic_energy_ev: np.ndarray,
    rng: np.random.Generator,
    *,
    constants: PhysicalConstants = PHYSICAL_CONSTANTS,
) -> np.ndarray:
    """Match the IPF's relativistic energy-to-speed conversion and isotropic direction."""
    energy = np.asarray(kinetic_energy_ev, dtype=float)
    if np.any(energy < 0):
        raise ValueError("kinetic energy cannot be negative")
    rest_ev = constants.proton_mass_ev
    speed = constants.speed_of_light_m_s * np.sqrt(
        np.clip(1.0 - (rest_ev / (rest_ev + energy)) ** 2, 0.0, None)
    )
    vz = rng.uniform(-1.0, 1.0, size=energy.shape) * speed
    azimuth = rng.uniform(0.0, 2.0 * np.pi, size=energy.shape)
    transverse = np.sqrt(np.clip(speed**2 - vz**2, 0.0, None))
    return np.column_stack((transverse * np.cos(azimuth), transverse * np.sin(azimuth), vz))


def nachtmann_shape(
    kinetic_energy_ev: np.ndarray | float,
    *,
    constants: PhysicalConstants = PHYSICAL_CONSTANTS,
) -> np.ndarray | float:
    """Return an alternate analytic Nachtmann recoil shape for sensitivity work.

    This non-production helper uses the standard ``g1 + a*g2`` form, with
    ``a = (1-lambda^2)/(1+3 lambda^2)``. It is algebraically preferable to
    the factorized transcription in the dissertation because it vanishes at
    the physical endpoint and reproduces the published mean recoil energy.
    Coulomb and radiative corrections are intentionally outside this baseline.
    """
    t = np.asarray(kinetic_energy_ev, dtype=float)
    scalar = t.ndim == 0
    delta = constants.neutron_proton_delta_ev
    sigma = 1.0 - (2.0 * constants.neutron_mass_ev * t) / (delta * delta)
    x = constants.electron_mass_ev / delta
    lam2 = constants.axial_vector_ratio**2
    correlation_a = (1.0 - lam2) / (1.0 + 3.0 * lam2)

    with np.errstate(invalid="ignore", divide="ignore"):
        one_minus = 1.0 - (x * x) / sigma
        phase_space = one_minus**2 * np.sqrt(np.clip(1.0 - sigma, 0.0, None))
        shared = (4.0 / 3.0) * one_minus * (1.0 - sigma)
        g1 = phase_space * (4.0 * (1.0 + (x * x) / sigma) - shared)
        g2 = phase_space * (4.0 * (1.0 + (x * x) / sigma - 2.0 * sigma) - shared)
        shape = g1 + correlation_a * g2

    endpoint = constants.proton_recoil_endpoint_ev
    valid = (t >= 0.0) & (t <= endpoint) & np.isfinite(shape)
    result = np.where(valid, np.clip(shape, 0.0, None), 0.0)
    return float(result) if scalar else result


def build_recoil_spectrum(
    n_points: int = 20_001,
    *,
    constants: HistoricalSourceRecoilConstants = HISTORICAL_SOURCE_RECOIL_CONSTANTS,
) -> RecoilSpectrum:
    """Build the validated production recoil spectrum.

    The generic public API intentionally delegates to the factorized 0--751 eV
    implementation so command-line, library, and dashboard defaults cannot select
    different recoil laws.  :func:`nachtmann_shape` remains available only as an
    explicitly called analytic sensitivity helper.
    """
    return build_dissertation_recoil_spectrum(n_points, constants=constants)


def sample_recoil_energy(
    size: int,
    rng: np.random.Generator,
    spectrum: RecoilSpectrum | None = None,
) -> np.ndarray:
    if size < 0:
        raise ValueError("size must be non-negative")
    spectrum = spectrum or build_recoil_spectrum()
    return np.interp(rng.random(size), spectrum.cdf, spectrum.energy_ev)


def sample_recoil_energy_rejection(
    size: int,
    rng: np.random.Generator,
    spectrum: RecoilSpectrum,
    *,
    candidate_batch: int = 8192,
) -> np.ndarray:
    """Sample recoil energy with the Appendix A von Neumann method.

    Candidate energies are uniform on the tabulated interval. A second uniform
    variate is compared with the linearly interpolated Nachtmann density. The
    implementation is vectorized, but the acceptance test is the same one used
    by the supplied procedure.
    """
    if size < 0 or candidate_batch < 1:
        raise ValueError("size must be non-negative and candidate_batch must be positive")
    if size == 0:
        return np.empty(0, dtype=float)
    energy = np.asarray(spectrum.energy_ev, dtype=float)
    density = np.asarray(spectrum.pdf_per_ev, dtype=float)
    if energy.ndim != 1 or density.shape != energy.shape or energy.size < 2:
        raise ValueError("spectrum arrays must be matching one-dimensional grids")
    if np.any(np.diff(energy) <= 0) or not np.all(np.isfinite(density)):
        raise ValueError("spectrum grid must be finite and strictly increasing")
    y_max = float(np.max(density))
    if y_max <= 0:
        raise ValueError("spectrum must contain positive probability density")

    accepted = np.empty(size, dtype=float)
    filled = 0
    while filled < size:
        needed = size - filled
        n_candidates = max(candidate_batch, 2 * needed)
        x = rng.uniform(float(energy[0]), float(energy[-1]), n_candidates)
        u = rng.uniform(0.0, y_max, n_candidates)
        keep = x[u < np.interp(x, energy, density)]
        take = min(needed, keep.size)
        if take:
            accepted[filled : filled + take] = keep[:take]
            filled += take
    return accepted


def sample_isotropic_velocity(
    kinetic_energy_ev: np.ndarray,
    rng: np.random.Generator,
    *,
    constants: PhysicalConstants = PHYSICAL_CONSTANTS,
) -> np.ndarray:
    """Sample nonrelativistic isotropic velocity vectors for proton energies."""
    energy = np.asarray(kinetic_energy_ev, dtype=float)
    if np.any(energy < 0):
        raise ValueError("kinetic energy cannot be negative")
    speed = np.sqrt(2.0 * energy * constants.proton_charge_c / constants.proton_mass_kg)
    cos_theta = rng.uniform(-1.0, 1.0, size=energy.shape)
    phi = rng.uniform(0.0, 2.0 * np.pi, size=energy.shape)
    sin_theta = np.sqrt(np.clip(1.0 - cos_theta**2, 0.0, None))
    return np.column_stack(
        (speed * sin_theta * np.cos(phi), speed * sin_theta * np.sin(phi), speed * cos_theta)
    )
