"""Axisymmetric electrostatic potential for the segmented proton trap.

The governing calculation is the Bertram integral printed in the dissertation and
implemented by the supplied procedure.  A literal direct-I0 quadrature is used for
automatic, configuration-specific convergence verification.  After that check, the
full interpolation grid is evaluated with the mathematically equivalent residue
representation of the same zero-to-infinity integral.  This preserves the source
physics without making every dashboard redraw repeat a very large oscillatory
quadrature.  Geometry is expressed in millimetres and potential in volts.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.integrate import quad
from scipy.interpolate import RegularGridInterpolator
from scipy.optimize import minimize_scalar
from scipy.special import i0, i0e, j0, j1, jn_zeros

from .geometry import WellGeometry
from .numerics import trapezoid


@dataclass(frozen=True, slots=True)
class QuadratureSettings:
    # A safe axis-level direct default. The production verification does not
    # assume this is universal: AutomaticQuadratureSettings selects k_max from
    # the actual geometry and probe radius. The historical 1.485 mm^-1 value is
    # available only through historical_source_quadrature_settings().
    k_max_per_mm: float = 4.0
    n_k: int = 32_769
    chunk_size: int = 8

    def __post_init__(self) -> None:
        if self.k_max_per_mm <= 0 or self.n_k < 1025 or self.chunk_size < 1:
            raise ValueError("invalid Bertram quadrature settings")


@dataclass(frozen=True, slots=True)
class BertramSeriesSettings:
    """Settings for the converged residue representation of Bertram's integral.

    The fixed-cutoff quadrature remains available through :func:`bertram_function`
    for source-reproduction audits.  Production potentials use the mathematically
    equivalent Bessel-zero series because it includes the infinite-k tail and
    converges exponentially away from an ideal electrode edge.
    """

    n_modes: int = 4_096
    chunk_size: int = 128

    def __post_init__(self) -> None:
        if self.n_modes < 128 or self.chunk_size < 1:
            raise ValueError("invalid converged Bertram settings")


@dataclass(frozen=True, slots=True)
class AutomaticQuadratureSettings:
    """Validated search policy for the literal Bertram integral.

    The candidate list deliberately contains the historical 1.485 mm^-1 limit,
    followed by progressively larger limits.  Convergence is accepted only when
    two successive direct calculations agree at all supplied probes.  The
    tolerance scales with the absolute applied voltage because Laplace's equation
    and this boundary-value problem are linear in that voltage.
    """

    k_max_candidates_per_mm: tuple[float, ...] = (1.485, 2.0, 4.0, 8.0, 16.0, 24.0, 32.0)
    samples_per_inverse_mm: int = 8_192
    relative_to_applied_voltage_tolerance: float = 1.0e-10
    absolute_tolerance_v: float = 1.0e-12
    chunk_size: int = 8

    def __post_init__(self) -> None:
        candidates = np.asarray(self.k_max_candidates_per_mm, dtype=float)
        if (
            candidates.size < 2
            or np.any(~np.isfinite(candidates))
            or np.any(candidates <= 0.0)
            or np.any(np.diff(candidates) <= 0.0)
        ):
            raise ValueError("automatic Bertram k_max candidates must be positive and increasing")
        if self.samples_per_inverse_mm < 1_024:
            raise ValueError("automatic Bertram sampling density is too small")
        if (
            self.relative_to_applied_voltage_tolerance <= 0.0
            or self.absolute_tolerance_v <= 0.0
            or self.chunk_size < 1
        ):
            raise ValueError("invalid automatic Bertram convergence settings")


@dataclass(frozen=True, slots=True)
class QuadratureConvergence:
    """Outcome of an automatic literal-integral convergence search."""

    k_max_per_mm: float
    n_k: int
    previous_k_max_per_mm: float
    maximum_successive_difference_v: float
    acceptance_tolerance_v: float
    bessel_ratio_evaluation: str
    candidates_tested: tuple[float, ...]


@dataclass(frozen=True, slots=True)
class FixedKmaxProbe:
    """Literal-integral values produced by one user-selected finite cutoff."""

    k_max_per_mm: float
    n_k: int
    samples_per_inverse_mm: int
    mirror_probe_z_mm: float
    mirror_probe_potential_v: float
    well_center_z_mm: float
    well_center_potential_v: float
    door_probe_z_mm: float
    door_probe_potential_v: float
    bessel_ratio_evaluation: str

    def as_dict(self) -> dict[str, float | int | str]:
        return {field: getattr(self, field) for field in self.__dataclass_fields__}


@dataclass(frozen=True, slots=True)
class PotentialDiagnostics:
    """Named boundary and on-axis probes for one selected trap well.

    Surface values are the imposed Dirichlet boundary conditions.  Axis values
    are solutions inside the vacuum bore and must not be described as electrode
    voltages.  Keeping both sets together prevents that scientifically important
    distinction from being lost in result exports.
    """

    applied_voltage_v: float
    electrode_radius_mm: float
    well_center_mm: float
    half_width_mm: float
    central_width_mm: float
    door_width_mm: float
    mirror_width_mm: float
    ideal_square_well_mirror_v: float
    ideal_square_well_center_v: float
    ideal_square_well_door_v: float
    mirror_surface_boundary_v: float
    central_surface_boundary_v: float
    door_surface_boundary_v: float
    on_axis_mirror_center_v: float
    on_axis_well_center_v: float
    on_axis_door_center_v: float
    on_axis_mirror_max_v: float
    on_axis_mirror_max_z_mm: float
    on_axis_door_max_v: float
    on_axis_door_max_z_mm: float
    mirror_max_barrier_above_center_v: float
    door_max_barrier_above_center_v: float
    direct_integral_mirror_max_v: float
    direct_integral_well_center_v: float
    direct_integral_door_max_v: float
    direct_integral_k_max_per_mm: float
    direct_integral_k_samples: float
    direct_integral_previous_k_max_per_mm: float
    direct_integral_successive_difference_v: float
    direct_integral_acceptance_tolerance_v: float
    direct_integral_bessel_ratio_evaluation: str
    direct_vs_residue_max_abs_difference_v: float

    def as_dict(self) -> dict[str, float | str]:
        result: dict[str, float | str] = {}
        for field in self.__dataclass_fields__:
            value = getattr(self, field)
            result[field] = str(value) if isinstance(value, str) else float(value)
        return result


@lru_cache(maxsize=16)
def _bertram_mode_data(n_modes: int) -> tuple[np.ndarray, np.ndarray]:
    roots = jn_zeros(0, n_modes)
    coefficients = 2.0 / (roots * j1(roots))
    roots.setflags(write=False)
    coefficients.setflags(write=False)
    return roots, coefficients


def historical_source_quadrature_settings(
    *, n_k: int = 32_769, chunk_size: int = 128
) -> QuadratureSettings:
    """Return a deterministic approximation to the IPF `Integrate1d` bounds.

    The source integrates from 1e-23 to 1485 m^-1, equivalent to 1.485 mm^-1.
    Historical's adaptive integrator is not reproduced bit-for-bit; this helper fixes
    the same upper bound for sensitivity and convergence comparisons.
    """
    return QuadratureSettings(k_max_per_mm=1.485, n_k=n_k, chunk_size=chunk_size)


def _bessel_ratio_with_method(
    k: np.ndarray, radius_mm: float, electrode_radius_mm: float
) -> tuple[np.ndarray, str]:
    """Evaluate the literal I0(kr)/I0(kR) ratio, with a logged overflow fallback.

    For all validated Mark II/Mark III automatic-search limits, SciPy's unscaled
    ``i0`` is finite and is used directly.  ``i0e`` is invoked only if a custom
    geometry/limit would overflow the two unscaled I0 evaluations.  The fallback
    is an algebraic rescaling of the same ratio, not a different function.
    """
    if radius_mm < 0 or radius_mm > electrode_radius_mm:
        raise ValueError("radius must lie inside the cylindrical electrode")
    if radius_mm == electrode_radius_mm:
        return np.ones_like(k), "exact_wall_ratio"
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        numerator = i0(k * radius_mm)
        denominator = i0(k * electrode_radius_mm)
        direct = numerator / denominator
    if np.all(np.isfinite(direct)):
        return direct, "scipy.special.i0_direct_ratio"
    numerator_scaled = i0e(k * radius_mm)
    denominator_scaled = i0e(k * electrode_radius_mm)
    stable = numerator_scaled / denominator_scaled * np.exp(k * (radius_mm - electrode_radius_mm))
    if not np.all(np.isfinite(stable)):
        raise FloatingPointError("I0(kr)/I0(kR) could not be evaluated safely")
    return stable, "algebraically_scaled_i0_ratio_overflow_fallback"


def _bessel_ratio(k: np.ndarray, radius_mm: float, electrode_radius_mm: float) -> np.ndarray:
    return _bessel_ratio_with_method(k, radius_mm, electrode_radius_mm)[0]


def _quadrature_settings_for_limit(
    k_max_per_mm: float, automatic: AutomaticQuadratureSettings
) -> QuadratureSettings:
    intervals = max(1_024, int(np.ceil(k_max_per_mm * automatic.samples_per_inverse_mm)))
    # An even number of intervals gives an odd number of grid points and keeps
    # every candidate on the same deterministic sampling-density policy.
    if intervals % 2:
        intervals += 1
    return QuadratureSettings(
        k_max_per_mm=float(k_max_per_mm),
        n_k=intervals + 1,
        chunk_size=automatic.chunk_size,
    )


def sine_over_k(k_per_mm: np.ndarray, z_mm: np.ndarray) -> np.ndarray:
    """Return ``sin(k*z)/k`` with its analytic value ``z`` at ``k=0``.

    NumPy's ``sinc(x)`` is ``sin(pi*x)/(pi*x)``.  Therefore
    ``z*sinc(k*z/pi)`` is algebraically identical to ``sin(k*z)/k`` and
    evaluates the removable zero-frequency limit without a branch or epsilon.
    """
    k = np.asarray(k_per_mm, dtype=float)
    z = np.asarray(z_mm, dtype=float)
    return z[..., None] * np.sinc((z[..., None] * k) / np.pi)


def bertram_function(
    radius_mm: float,
    z_mm: np.ndarray | float,
    electrode_radius_mm: float,
    *,
    settings: QuadratureSettings | None = None,
) -> np.ndarray | float:
    """Evaluate B(r,z) by direct quadrature.

    ``B(r,z) = (2/pi) integral_0^inf [I0(kr)/I0(kR)] sin(kz)/k dk``.
    At the cylinder wall the exact boundary value is ``sign(z)``.
    """
    settings = settings or QuadratureSettings()
    z = np.asarray(z_mm, dtype=float)
    scalar = z.ndim == 0
    z_flat = np.atleast_1d(z).ravel()
    if radius_mm < 0 or radius_mm > electrode_radius_mm:
        raise ValueError("radius must lie in [0, electrode_radius_mm]")
    if radius_mm == electrode_radius_mm:
        result = np.sign(z_flat)
        result[z_flat == 0.0] = 0.0
        return float(result[0]) if scalar else result.reshape(z.shape)

    k = np.linspace(0.0, settings.k_max_per_mm, settings.n_k)
    ratio = _bessel_ratio(k, radius_mm, electrode_radius_mm)
    result = np.empty_like(z_flat)
    for start in range(0, z_flat.size, settings.chunk_size):
        stop = min(start + settings.chunk_size, z_flat.size)
        z_chunk = z_flat[start:stop]
        # z*sinc(kz/pi) is the stable form of sin(kz)/k, including k=0.
        kernel = sine_over_k(k, z_chunk)
        result[start:stop] = (2.0 / np.pi) * trapezoid(kernel * ratio[None, :], k, axis=1)
    return float(result[0]) if scalar else result.reshape(z.shape)


def direct_trap_potential_v(
    radius_mm: float,
    z_global_mm: np.ndarray | float,
    well: WellGeometry,
    electrode_radius_mm: float,
    voltage_v: float = 800.0,
    *,
    settings: QuadratureSettings | None = None,
) -> np.ndarray | float:
    """Evaluate the four-term thesis potential by direct fixed-grid quadrature.

    The printed form ``V0 * (1 + four_terms) - V0`` is evaluated after the exact
    algebraic cancellation ``+V0 - V0``, leaving ``V0 * four_terms``. This is not
    a numerical re-zeroing operation.

    Unlike evaluating four nearly unit-valued Bertram functions separately, this
    routine combines their sine kernels before integration, matching the supplied
    procedure's ``T1 + T2 + T3 + T4`` integrand and avoiding long-well
    cancellation.  The default is a convergence-audit setting; production grids
    use :func:`trap_potential_v`, the complete residue evaluation of the same
    zero-to-infinity integral.
    """
    settings = settings or QuadratureSettings(k_max_per_mm=4.0, n_k=32_769, chunk_size=8)
    z = np.asarray(z_global_mm, dtype=float)
    scalar = z.ndim == 0
    z_flat = np.atleast_1d(z).ravel()
    if radius_mm < 0 or radius_mm > electrode_radius_mm:
        raise ValueError("radius must lie in [0, electrode_radius_mm]")
    if radius_mm == electrode_radius_mm:
        boundary = boundary_potential_v(z_flat, well, voltage_v)
        return float(boundary[0]) if scalar else boundary.reshape(z.shape)

    k = np.linspace(0.0, settings.k_max_per_mm, settings.n_k)
    ratio = _bessel_ratio(k, radius_mm, electrode_radius_mm)
    # Use the faces directly. Reconstructing them from the center and width
    # loses significant digits for samples right on an electrode edge.
    faces = np.asarray(
        [well.door_high_mm, well.door_low_mm, well.mirror_high_mm, well.mirror_low_mm]
    )
    weights = np.asarray([-0.5, 0.5, -0.5, 0.5])
    result = np.empty_like(z_flat)
    for start in range(0, z_flat.size, settings.chunk_size):
        stop = min(start + settings.chunk_size, z_flat.size)
        arguments = z_flat[start:stop, None] - faces[None, :]
        kernel = arguments[:, :, None] * np.sinc(arguments[:, :, None] * k[None, None, :] / np.pi)
        combined_kernel = np.sum(weights[None, :, None] * kernel, axis=1)
        result[start:stop] = (
            voltage_v * (2.0 / np.pi) * trapezoid(combined_kernel * ratio[None, :], k, axis=1)
        )
    return float(result[0]) if scalar else result.reshape(z.shape)


def auto_converged_direct_trap_potential_v(
    radius_mm: float,
    z_global_mm: np.ndarray | float,
    well: WellGeometry,
    electrode_radius_mm: float,
    voltage_v: float = 800.0,
    *,
    automatic: AutomaticQuadratureSettings | None = None,
) -> tuple[np.ndarray | float, QuadratureConvergence]:
    """Evaluate the literal thesis equation and select a converged ``k_max``.

    Successive members of the documented candidate sequence are compared at all
    requested z probes.  Nothing is rounded, sign-corrected, clipped, or forced
    to a boundary value unless the requested radius is exactly the electrode
    surface, where the Dirichlet boundary condition itself is the exact answer.
    """
    automatic = automatic or AutomaticQuadratureSettings()
    z = np.asarray(z_global_mm, dtype=float)
    scalar = z.ndim == 0
    tested: list[float] = []
    previous: np.ndarray | None = None
    previous_limit = float("nan")
    tolerance = max(
        automatic.absolute_tolerance_v,
        abs(float(voltage_v)) * automatic.relative_to_applied_voltage_tolerance,
    )
    final_method = "scipy.special.i0_direct_ratio"
    for candidate in automatic.k_max_candidates_per_mm:
        quadrature = _quadrature_settings_for_limit(candidate, automatic)
        values = np.asarray(
            direct_trap_potential_v(
                radius_mm,
                z,
                well,
                electrode_radius_mm,
                voltage_v,
                settings=quadrature,
            ),
            dtype=float,
        )
        _, final_method = _bessel_ratio_with_method(
            np.asarray([0.0, candidate]), radius_mm, electrode_radius_mm
        )
        tested.append(float(candidate))
        if previous is not None:
            difference = float(np.max(np.abs(values - previous)))
            if difference <= tolerance:
                report = QuadratureConvergence(
                    k_max_per_mm=float(candidate),
                    n_k=int(quadrature.n_k),
                    previous_k_max_per_mm=float(previous_limit),
                    maximum_successive_difference_v=difference,
                    acceptance_tolerance_v=float(tolerance),
                    bessel_ratio_evaluation=final_method,
                    candidates_tested=tuple(tested),
                )
                result: np.ndarray | float = float(values) if scalar else values.reshape(z.shape)
                return result, report
        previous = values
        previous_limit = float(candidate)
    raise RuntimeError(
        "Literal Bertram quadrature did not converge within the validated k_max search "
        f"through {tested[-1]:g} mm^-1; increase the verified search range before using "
        "this geometry."
    )


def fixed_kmax_region_probe(
    well: WellGeometry,
    electrode_radius_mm: float,
    voltage_v: float,
    *,
    k_max_per_mm: float,
    mirror_probe_z_mm: float,
    door_probe_z_mm: float,
    samples_per_inverse_mm: int = 8_192,
    chunk_size: int = 8,
) -> FixedKmaxProbe:
    """Evaluate the literal Bertram integral with an explicit finite ``k_max``.

    The mirror and door coordinates should normally be the maximum locations
    obtained from the automatically converged complete solution. Holding those
    physical probe locations fixed isolates cutoff error from peak-finding error.
    This sensitivity calculation never replaces the automatically verified
    production potential.
    """
    if not np.isfinite(k_max_per_mm) or k_max_per_mm <= 0.0:
        raise ValueError("k_max_per_mm must be positive and finite")
    if samples_per_inverse_mm < 1_024 or chunk_size < 1:
        raise ValueError("fixed-kmax sampling density or chunk size is invalid")
    automatic = AutomaticQuadratureSettings(
        samples_per_inverse_mm=int(samples_per_inverse_mm),
        chunk_size=int(chunk_size),
    )
    quadrature = _quadrature_settings_for_limit(float(k_max_per_mm), automatic)
    probe_z = np.asarray(
        [float(mirror_probe_z_mm), float(well.center_mm), float(door_probe_z_mm)],
        dtype=float,
    )
    values = np.asarray(
        direct_trap_potential_v(
            0.0,
            probe_z,
            well,
            electrode_radius_mm,
            voltage_v,
            settings=quadrature,
        ),
        dtype=float,
    )
    _, method = _bessel_ratio_with_method(
        np.asarray([0.0, float(k_max_per_mm)]), 0.0, electrode_radius_mm
    )
    return FixedKmaxProbe(
        k_max_per_mm=float(k_max_per_mm),
        n_k=int(quadrature.n_k),
        samples_per_inverse_mm=int(samples_per_inverse_mm),
        mirror_probe_z_mm=float(probe_z[0]),
        mirror_probe_potential_v=float(values[0]),
        well_center_z_mm=float(probe_z[1]),
        well_center_potential_v=float(values[1]),
        door_probe_z_mm=float(probe_z[2]),
        door_probe_potential_v=float(values[2]),
        bessel_ratio_evaluation=method,
    )


@lru_cache(maxsize=4096)
def _near_edge(r: float, z: float, bore: float) -> float:
    """Integrate a single step where the finite mode sum converges slowly."""
    if z == 0.0:
        return 0.0
    # Subtract exp(-k*(R-r)), whose sine integral is atan(z/(R-r)).
    # The remainder is regular at k=0. The scaled Bessel functions stay finite.
    gap = bore - r

    def remainder(k: float) -> float:
        if k == 0:
            return gap
        return np.exp(-gap * k) * (i0e(k * r) / i0e(k * bore) - 1.0) / k

    # Divide the integral into octaves to resolve the scale of the bore
    # even when a sample lies very close to its wall.
    value = np.arctan2(z, gap)
    lo, hi = 0.0, 1.0 / bore
    while lo * gap < 40:
        part, err = quad(remainder, lo, hi, weight="sin", wvar=z, epsabs=1e-13, epsrel=1e-12)
        if not np.isfinite(part) or err > 1e-10:
            raise ArithmeticError("Bertram edge integral did not converge")
        value += part
        lo, hi = hi, 2.0 * hi
    return float(2 * value / np.pi)


def converged_bertram_function(
    radius_mm: float,
    z_mm: np.ndarray | float,
    electrode_radius_mm: float,
    *,
    settings: BertramSeriesSettings | None = None,
) -> np.ndarray | float:
    r"""Evaluate the complete Bertram integral through its residue series.

    If ``alpha_n`` is the nth positive zero of ``J0``, contour evaluation of
    Bertram's integral gives, for nonzero ``z``,

    ``B(r,z) = sign(z) [1 - 2 sum_n J0(alpha_n r/R)
    exp(-alpha_n |z|/R)/(alpha_n J1(alpha_n))]``.

    This is the same harmonic function as the zero-to-infinity integral, not a
    different electrostatic model.  It avoids the slowly convergent high-k tail
    close to the cylindrical wall and the false negative values produced when a
    cutoff validated only for a short well is reused for a long well.
    """
    settings = settings or BertramSeriesSettings()
    z = np.asarray(z_mm, dtype=float)
    scalar = z.ndim == 0
    z_flat = np.atleast_1d(z).ravel()
    if radius_mm < 0 or radius_mm > electrode_radius_mm:
        raise ValueError("radius must lie in [0, electrode_radius_mm]")
    if radius_mm == electrode_radius_mm:
        result = np.sign(z_flat)
        result[z_flat == 0.0] = 0.0
        return float(result[0]) if scalar else result.reshape(z.shape)

    roots, coefficients = _bertram_mode_data(settings.n_modes)
    radial = j0(roots * radius_mm / electrode_radius_mm) * coefficients
    result = np.empty_like(z_flat)
    for start in range(0, z_flat.size, settings.chunk_size):
        stop = min(start + settings.chunk_size, z_flat.size)
        z_chunk = z_flat[start:stop]
        absolute_z = np.abs(z_chunk)
        decay = np.exp(-absolute_z[:, None] * roots[None, :] / electrode_radius_mm)
        values = np.sign(z_chunk) * (1.0 - decay @ radial)
        for i in np.flatnonzero(absolute_z * roots[-1] < 32 * electrode_radius_mm):
            values[i] = _near_edge(radius_mm, float(z_chunk[i]), electrode_radius_mm)
        result[start:stop] = values
    return float(result[0]) if scalar else result.reshape(z.shape)


def trap_potential_v(
    radius_mm: float,
    z_global_mm: np.ndarray | float,
    well: WellGeometry,
    electrode_radius_mm: float,
    voltage_v: float = 800.0,
    *,
    settings: BertramSeriesSettings | None = None,
) -> np.ndarray | float:
    """Evaluate the trap potential from the complete Bertram solution.

    This is the Bessel-zero evaluation of the same integral used by
    :func:`direct_trap_potential_v`; it is accepted for a grid only after direct
    I0-ratio verification. Door and mirror widths are kept separate, as required
    for measured or user-supplied element dimensions. No interior value is
    clamped to zero.
    """
    settings = settings or BertramSeriesSettings()
    z = np.asarray(z_global_mm, dtype=float)
    scalar = z.ndim == 0
    z_flat = np.atleast_1d(z).ravel()
    if radius_mm < 0 or radius_mm > electrode_radius_mm:
        raise ValueError("radius must lie in [0, electrode_radius_mm]")
    if radius_mm == electrode_radius_mm:
        boundary = boundary_potential_v(z_flat, well, voltage_v)
        return float(boundary[0]) if scalar else boundary.reshape(z.shape)

    roots, coefficients = _bertram_mode_data(settings.n_modes)
    radial = j0(roots * radius_mm / electrode_radius_mm) * coefficients
    # Use the faces directly. Reconstructing them from the center and width
    # loses significant digits for samples right on an electrode edge.
    faces = np.asarray(
        [well.door_high_mm, well.door_low_mm, well.mirror_high_mm, well.mirror_low_mm]
    )
    weights = np.asarray([-0.5, 0.5, -0.5, 0.5])
    result = np.empty_like(z_flat)
    for start in range(0, z_flat.size, settings.chunk_size):
        stop = min(start + settings.chunk_size, z_flat.size)
        arguments = z_flat[start:stop, None] - faces[None, :]
        signs = np.sign(arguments)
        constant = signs @ weights
        # Combine the four shifted terms mode-by-mode.  This mirrors the supplied
        # procedure's combined integrand and avoids subtracting four values of B
        # that are individually indistinguishable from one in a long well.
        exponential = np.exp(
            -np.abs(arguments)[:, :, None] * roots[None, None, :] / electrode_radius_mm
        )
        tail_weights = np.sum(
            weights[None, :, None] * signs[:, :, None] * exponential,
            axis=1,
        )
        combined = constant - tail_weights @ radial
        # At an edge even rounding in the construction of the well center
        # can choose a spurious one-sided value of the truncated series.
        close = np.abs(arguments) * roots[-1] < 32 * electrode_radius_mm
        for i, j in np.argwhere(close):
            old = signs[i, j] * (1.0 - exponential[i, j] @ radial)
            exact = _near_edge(radius_mm, float(arguments[i, j]), electrode_radius_mm)
            combined[i] += weights[j] * (exact - old)
        result[start:stop] = voltage_v * combined
    return float(result[0]) if scalar else result.reshape(z.shape)


def potential_diagnostics(
    well: WellGeometry,
    electrode_radius_mm: float,
    voltage_v: float = 800.0,
    *,
    settings: BertramSeriesSettings | None = None,
    automatic_settings: AutomaticQuadratureSettings | None = None,
) -> PotentialDiagnostics:
    """Evaluate unambiguous surface, axis, and barrier diagnostics.

    The three surface probes use the exact piecewise boundary condition at
    ``r=R``.  The three axis probes use the complete Bertram solution at
    ``r=0``.  Barrier values are potential differences relative to the on-axis
    well-center probe and are therefore the electrostatic quantities relevant to
    longitudinal confinement (before the magnetic-moment term is added).
    """
    settings = settings or BertramSeriesSettings()
    automatic_settings = automatic_settings or AutomaticQuadratureSettings()
    mirror_z = 0.5 * (well.mirror_low_mm + well.mirror_high_mm)
    door_z = 0.5 * (well.door_low_mm + well.door_high_mm)
    probe_z = np.asarray([mirror_z, well.center_mm, door_z], dtype=float)
    surface = boundary_potential_v(probe_z, well, voltage_v)
    axis = np.asarray(
        trap_potential_v(
            0.0,
            probe_z,
            well,
            electrode_radius_mm,
            voltage_v,
            settings=settings,
        ),
        dtype=float,
    )

    def negative_axis_potential(z_value: float) -> float:
        return -float(
            trap_potential_v(
                0.0,
                z_value,
                well,
                electrode_radius_mm,
                voltage_v,
                settings=settings,
            )
        )

    mirror_maximum = minimize_scalar(
        negative_axis_potential,
        bounds=(well.mirror_low_mm, well.mirror_high_mm),
        method="bounded",
        options={"xatol": 1e-10},
    )
    door_maximum = minimize_scalar(
        negative_axis_potential,
        bounds=(well.door_low_mm, well.door_high_mm),
        method="bounded",
        options={"xatol": 1e-10},
    )
    if not mirror_maximum.success or not door_maximum.success:
        raise RuntimeError("failed to locate the on-axis powered-region potential maxima")
    mirror_max_z = float(mirror_maximum.x)
    door_max_z = float(door_maximum.x)
    residue_values = np.asarray([-mirror_maximum.fun, axis[1], -door_maximum.fun], dtype=float)
    direct_raw, direct_report = auto_converged_direct_trap_potential_v(
        0.0,
        np.asarray([mirror_max_z, well.center_mm, door_max_z]),
        well,
        electrode_radius_mm,
        voltage_v,
        automatic=automatic_settings,
    )
    direct_values = np.asarray(direct_raw, dtype=float)
    direct_vs_residue = float(np.max(np.abs(direct_values - residue_values)))
    direct_allowed = max(
        direct_report.acceptance_tolerance_v,
        direct_report.maximum_successive_difference_v
        + 16.0 * np.finfo(float).eps * max(abs(voltage_v), 1.0),
    )
    if direct_vs_residue > direct_allowed:
        raise RuntimeError(
            "Axis diagnostics failed their literal Bertram-equation verification: "
            f"{direct_vs_residue:.6g} V exceeds {direct_allowed:.6g} V."
        )
    return PotentialDiagnostics(
        applied_voltage_v=float(voltage_v),
        electrode_radius_mm=float(electrode_radius_mm),
        well_center_mm=float(well.center_mm),
        half_width_mm=float(well.half_width_mm),
        central_width_mm=float(2.0 * well.half_width_mm),
        door_width_mm=float(well.door_width_mm),
        mirror_width_mm=float(well.mirror_width_mm),
        ideal_square_well_mirror_v=float(voltage_v),
        ideal_square_well_center_v=0.0,
        ideal_square_well_door_v=float(voltage_v),
        mirror_surface_boundary_v=float(surface[0]),
        central_surface_boundary_v=float(surface[1]),
        door_surface_boundary_v=float(surface[2]),
        on_axis_mirror_center_v=float(axis[0]),
        on_axis_well_center_v=float(axis[1]),
        on_axis_door_center_v=float(axis[2]),
        on_axis_mirror_max_v=float(residue_values[0]),
        on_axis_mirror_max_z_mm=mirror_max_z,
        on_axis_door_max_v=float(residue_values[2]),
        on_axis_door_max_z_mm=door_max_z,
        mirror_max_barrier_above_center_v=float(residue_values[0] - residue_values[1]),
        door_max_barrier_above_center_v=float(residue_values[2] - residue_values[1]),
        direct_integral_mirror_max_v=float(direct_values[0]),
        direct_integral_well_center_v=float(direct_values[1]),
        direct_integral_door_max_v=float(direct_values[2]),
        direct_integral_k_max_per_mm=float(direct_report.k_max_per_mm),
        direct_integral_k_samples=float(direct_report.n_k),
        direct_integral_previous_k_max_per_mm=float(direct_report.previous_k_max_per_mm),
        direct_integral_successive_difference_v=float(
            direct_report.maximum_successive_difference_v
        ),
        direct_integral_acceptance_tolerance_v=float(direct_report.acceptance_tolerance_v),
        direct_integral_bessel_ratio_evaluation=direct_report.bessel_ratio_evaluation,
        direct_vs_residue_max_abs_difference_v=direct_vs_residue,
    )


class ElectrostaticPotential:
    """Interpolated two-dimensional potential ``phi(r,z)`` in volts."""

    def __init__(
        self,
        radius_mm: np.ndarray,
        z_mm: np.ndarray,
        potential_v: np.ndarray,
        *,
        metadata: dict[str, object] | None = None,
    ) -> None:
        self.radius_mm = np.asarray(radius_mm, dtype=float)
        self.z_mm = np.asarray(z_mm, dtype=float)
        self.potential_grid_v = np.asarray(potential_v, dtype=float)
        self.metadata = dict(metadata or {})
        expected = (self.radius_mm.size, self.z_mm.size)
        if self.potential_grid_v.shape != expected:
            raise ValueError(f"potential grid shape {self.potential_grid_v.shape} != {expected}")
        if np.any(np.diff(self.radius_mm) <= 0) or np.any(np.diff(self.z_mm) <= 0):
            raise ValueError("potential coordinates must be strictly increasing")
        if not np.all(np.isfinite(self.potential_grid_v)):
            raise ValueError("potential grid contains non-finite values")
        self._interpolator = RegularGridInterpolator(
            (self.radius_mm, self.z_mm), self.potential_grid_v, bounds_error=True
        )

    @classmethod
    def build(
        cls,
        well: WellGeometry,
        electrode_radius_mm: float,
        *,
        voltage_v: float = 800.0,
        radius_step_mm: float = 0.25,
        z_step_mm: float = 0.25,
        z_min_mm: float = 0.0,
        z_max_mm: float = 400.0,
        max_radius_mm: float | None = None,
        settings: BertramSeriesSettings | None = None,
        automatic_settings: AutomaticQuadratureSettings | None = None,
    ) -> ElectrostaticPotential:
        if radius_step_mm <= 0 or z_step_mm <= 0:
            raise ValueError("potential grid steps must be positive")
        if z_max_mm <= z_min_mm:
            raise ValueError("z_max_mm must exceed z_min_mm")
        max_radius = (
            min(12.0, electrode_radius_mm - 0.1) if max_radius_mm is None else float(max_radius_mm)
        )
        if max_radius <= 0 or max_radius >= electrode_radius_mm:
            raise ValueError("max_radius_mm must lie strictly inside the electrode radius")

        def inclusive_axis(start: float, stop: float, step: float) -> np.ndarray:
            """Build a monotonic grid that never overshoots its declared domain."""
            axis = np.arange(start, stop, step, dtype=float)
            if axis.size == 0 or not np.isclose(axis[-1], stop, rtol=0.0, atol=1e-12):
                axis = np.append(axis, stop)
            else:
                axis[-1] = stop
            return axis

        radius = inclusive_axis(0.0, max_radius, radius_step_mm)
        z = inclusive_axis(z_min_mm, z_max_mm, z_step_mm)
        series_settings = settings or BertramSeriesSettings()
        automatic = automatic_settings or AutomaticQuadratureSettings()
        grid = np.empty((radius.size, z.size), dtype=float)
        for index, r in enumerate(radius):
            grid[index] = trap_potential_v(
                float(r), z, well, electrode_radius_mm, voltage_v, settings=series_settings
            )

        # A harmonic potential cannot overshoot its boundary voltages.
        lower, upper = sorted((0.0, voltage_v))
        if not np.isfinite(grid).all() or grid.min() < lower or grid.max() > upper + 1e-9:
            raise RuntimeError(
                "Bertram grid outside the electrode voltage range. Check the mesh and series convergence."
            )

        # Literal Eq. (5.10)-(5.11) verification of every newly built grid.  The
        # last validation radius follows the supplied procedure's r <= 12 mm
        # domain; the residue form remains preferable in the arbitrarily thin
        # boundary layer immediately next to r=R because direct-I0 quadrature
        # there requires an impractically large high-k tail.
        validation_radius_limit = min(max_radius, 12.0, electrode_radius_mm - 1.0e-6)
        validation_radii = np.unique(
            np.clip(
                np.asarray(
                    [
                        0.0,
                        0.5 * electrode_radius_mm,
                        0.85 * electrode_radius_mm,
                        validation_radius_limit,
                    ]
                ),
                0.0,
                validation_radius_limit,
            )
        )
        edge_offset = min(0.25, 0.1 * well.door_width_mm, 0.1 * well.mirror_width_mm)
        validation_z = np.unique(
            np.asarray(
                [
                    well.mirror_low_mm + edge_offset,
                    0.5 * (well.mirror_low_mm + well.mirror_high_mm),
                    well.mirror_high_mm - edge_offset,
                    well.central_low_mm + edge_offset,
                    well.center_mm,
                    well.central_high_mm - edge_offset,
                    well.door_low_mm + edge_offset,
                    0.5 * (well.door_low_mm + well.door_high_mm),
                    well.door_high_mm - edge_offset,
                ],
                dtype=float,
            )
        )
        largest_direct_difference = 0.0
        largest_successive_difference = 0.0
        selected_reports: list[QuadratureConvergence] = []
        ratio_methods: set[str] = set()
        for validation_radius in validation_radii:
            direct_values, report = auto_converged_direct_trap_potential_v(
                float(validation_radius),
                validation_z,
                well,
                electrode_radius_mm,
                voltage_v,
                automatic=automatic,
            )
            accelerated_values = np.asarray(
                trap_potential_v(
                    float(validation_radius),
                    validation_z,
                    well,
                    electrode_radius_mm,
                    voltage_v,
                    settings=series_settings,
                ),
                dtype=float,
            )
            largest_direct_difference = max(
                largest_direct_difference,
                float(np.max(np.abs(np.asarray(direct_values) - accelerated_values))),
            )
            largest_successive_difference = max(
                largest_successive_difference, report.maximum_successive_difference_v
            )
            selected_reports.append(report)
            ratio_methods.add(report.bessel_ratio_evaluation)
        verification_tolerance = max(
            automatic.absolute_tolerance_v,
            abs(float(voltage_v)) * automatic.relative_to_applied_voltage_tolerance,
        )
        # The final direct value can differ from the infinite-tail result by up
        # to the measured last-step change; use that observed bound plus a small
        # floating-point allowance rather than an arbitrary physics correction.
        allowed_direct_difference = max(
            verification_tolerance,
            largest_successive_difference + 16.0 * np.finfo(float).eps * max(abs(voltage_v), 1.0),
        )
        if largest_direct_difference > allowed_direct_difference:
            raise RuntimeError(
                "The accelerated potential grid failed its literal Bertram-equation "
                f"verification: {largest_direct_difference:.6g} V exceeds "
                f"{allowed_direct_difference:.6g} V."
            )
        diagnostics = potential_diagnostics(
            well,
            electrode_radius_mm,
            voltage_v,
            settings=series_settings,
            automatic_settings=automatic,
        )
        grid_report = max(selected_reports, key=lambda item: item.k_max_per_mm)
        return cls(
            radius,
            z,
            grid,
            metadata={
                "method": "literal_bertram_verified_residue_acceleration",
                "governing_bertram_function": (
                    "(2/pi)*integral_0^infinity[I0(k*r)/I0(k*R)]*sin(k*z)/k dk"
                ),
                "governing_potential_equation": (
                    "V0/2[-B(r,z-l-d1)+B(r,z-l)-B(r,z+l)+B(r,z+l+d2)]"
                ),
                "voltage_v": float(voltage_v),
                "minimum_v": float(grid.min()),
                "maximum_v": float(grid.max()),
                "electrode_radius_mm": float(electrode_radius_mm),
                "radius_step_mm": float(radius_step_mm),
                "z_step_mm": float(z_step_mm),
                "bertram_series_modes": int(series_settings.n_modes),
                "bertram_chunk_size": int(series_settings.chunk_size),
                "direct_quadrature_selection": "automatic_successive_k_max_convergence",
                "direct_quadrature_k_max_per_mm": float(grid_report.k_max_per_mm),
                "direct_quadrature_previous_k_max_per_mm": float(grid_report.previous_k_max_per_mm),
                "direct_quadrature_n_k": int(grid_report.n_k),
                "direct_quadrature_samples_per_inverse_mm": int(automatic.samples_per_inverse_mm),
                "direct_quadrature_candidates_per_mm": list(automatic.k_max_candidates_per_mm),
                "direct_quadrature_acceptance_tolerance_v": float(
                    grid_report.acceptance_tolerance_v
                ),
                "direct_quadrature_max_successive_difference_v": float(
                    largest_successive_difference
                ),
                "direct_vs_accelerated_max_abs_difference_v": float(largest_direct_difference),
                "direct_verification_radius_limit_mm": float(validation_radius_limit),
                "direct_verification_radii_mm": validation_radii.tolist(),
                "direct_verification_z_mm": validation_z.tolist(),
                "bessel_ratio_evaluation": ";".join(sorted(ratio_methods)),
                "no_potential_clipping_or_zero_forcing": True,
                **{f"diagnostic_{key}": value for key, value in diagnostics.as_dict().items()},
            },
        )

    def contains(self, xyz_mm: np.ndarray) -> np.ndarray | bool:
        points = np.asarray(xyz_mm, dtype=float)
        scalar = points.ndim == 1
        points = np.atleast_2d(points)
        radius = np.hypot(points[:, 0], points[:, 1])
        mask = (
            (radius >= self.radius_mm[0])
            & (radius <= self.radius_mm[-1])
            & (points[:, 2] >= self.z_mm[0])
            & (points[:, 2] <= self.z_mm[-1])
        )
        return bool(mask[0]) if scalar else mask

    def value_v(self, xyz_mm: np.ndarray) -> np.ndarray | float:
        points = np.asarray(xyz_mm, dtype=float)
        scalar = points.ndim == 1
        points = np.atleast_2d(points)
        if points.shape[1] != 3:
            raise ValueError("xyz_mm must have shape (3,) or (N,3)")
        radius = np.hypot(points[:, 0], points[:, 1])
        query = np.column_stack((radius, points[:, 2]))
        values = self._interpolator(query)
        return float(values[0]) if scalar else values

    def save(self, path: str | Path, **metadata: object) -> None:
        combined = {**self.metadata, **metadata}
        np.savez_compressed(
            path,
            radius_mm=self.radius_mm,
            z_mm=self.z_mm,
            potential_v=self.potential_grid_v,
            metadata=np.asarray(json.dumps(combined, default=lambda x: x.tolist())),
        )

    @classmethod
    def load(cls, path: str | Path) -> ElectrostaticPotential:
        with np.load(path, allow_pickle=False) as data:
            metadata: dict[str, object] = {}
            if "metadata" in data and data["metadata"].size:
                value = json.loads(str(data["metadata"].ravel()[0]))
                if isinstance(value, dict):
                    metadata = value
            return cls(data["radius_mm"], data["z_mm"], data["potential_v"], metadata=metadata)


def boundary_potential_v(
    z_global_mm: np.ndarray, well: WellGeometry, voltage_v: float = 800.0
) -> np.ndarray:
    """Exact piecewise boundary condition at the electrode radius."""
    z = np.asarray(z_global_mm, dtype=float)
    result = np.zeros_like(z)
    in_mirror = (z >= well.mirror_low_mm) & (z <= well.mirror_high_mm)
    in_door = (z >= well.door_low_mm) & (z <= well.door_high_mm)
    result[in_mirror | in_door] = voltage_v
    return result
