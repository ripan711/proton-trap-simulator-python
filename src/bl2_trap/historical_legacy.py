"""Explicit compatibility helpers for the supplied Historical Pro procedure.

This module separates *source-exact* behavior from the validated scientific
implementation.  It is intended for audits, sensitivity studies, and future
cross-language regression—not as the default production model.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

import numpy as np

from .constants import PHYSICAL_CONSTANTS
from .geometry import WellGeometry
from .trajectory import FieldLike, PotentialLike, TrajectoryResult, TrajectoryStatus


class HistoricalCompatibilityMode(StrEnum):
    SOURCE_EXACT = "source_exact"
    THESIS_VALIDATED = "thesis_validated"


@dataclass(frozen=True, slots=True)
class HistoricalProcedureConstants:
    electrode_length_m: float = 0.0186
    separation_m: float = 0.003
    electrode_radius_m: float = 0.013
    total_electrodes: int = 16
    downstream_edge_m: float = 0.022
    well_voltage_v: float = 800.0
    uniform_field_t: float = 4.5749
    source_upstream_radius_value: float = 3.27
    source_downstream_radius_value: float = 6.56
    source_separation_value: float = 1700.0
    source_active_divergence_value: float = 0.120
    source_radial_bin_m: float = 0.0001
    source_image_pixel_mm: float = 0.2
    source_potential_r_max_mm: float = 12.0
    source_potential_z_max_mm: float = 600.0
    source_potential_center_index_mm: float = 301.0
    bertram_k_min_per_m: float = 1e-23
    bertram_k_max_per_m: float = 1485.0
    source_recoil_endpoint_ev: float = 751.0
    time_step_cyclotron_multiplier: float = 5.0


HISTORICAL_CONSTANTS = HistoricalProcedureConstants()


def source_seed(central_electrodes: int) -> float:
    """Return the procedure's `0.01 * n` random seed value."""
    if central_electrodes <= 0:
        raise ValueError("central_electrodes must be positive")
    return 0.01 * central_electrodes


def source_potential_well_dimensions_m(
    central_electrodes: int,
    door_mirror_electrodes: int,
    *,
    constants: HistoricalProcedureConstants = HISTORICAL_CONSTANTS,
) -> tuple[float, float]:
    """Return `(half_width, wall_width)` from the Historical procedure formulas."""
    if central_electrodes <= 0 or door_mirror_electrodes <= 0:
        raise ValueError("electrode counts must be positive")
    total_width = constants.electrode_length_m * central_electrodes + constants.separation_m * (
        central_electrodes + 1
    )
    wall_width = constants.electrode_length_m * door_mirror_electrodes + constants.separation_m * (
        door_mirror_electrodes - 1
    )
    return 0.5 * total_width, wall_width


def source_mark_ii_boundaries_mm(
    central_electrodes: int,
    *,
    door_start_electrode: int = 1,
    door_mirror_electrodes: int = 3,
    constants: HistoricalProcedureConstants = HISTORICAL_CONSTANTS,
) -> WellGeometry:
    """Reproduce the Mark II global-z position formulas in the procedure."""
    half_width_m, wall_width_m = source_potential_well_dimensions_m(
        central_electrodes, door_mirror_electrodes, constants=constants
    )
    door_start_m = constants.downstream_edge_m + (
        constants.total_electrodes - (door_start_electrode + door_mirror_electrodes) + 1
    ) * (constants.electrode_length_m + constants.separation_m)
    door_end_m = door_start_m + wall_width_m
    center_m = door_start_m - half_width_m
    mirror_end_m = door_start_m - 2.0 * half_width_m
    mirror_start_m = mirror_end_m - wall_width_m
    return WellGeometry(
        mirror_low_mm=mirror_start_m * 1e3,
        mirror_high_mm=mirror_end_m * 1e3,
        door_low_mm=door_start_m * 1e3,
        door_high_mm=door_end_m * 1e3,
        center_mm=center_m * 1e3,
        half_width_mm=half_width_m * 1e3,
        mirror_width_mm=wall_width_m * 1e3,
        door_width_mm=wall_width_m * 1e3,
        central_low_mm=mirror_end_m * 1e3,
        central_high_mm=door_start_m * 1e3,
    )


def source_radius_axis_mm(
    n_bins: int,
    *,
    constants: HistoricalProcedureConstants = HISTORICAL_CONSTANTS,
) -> np.ndarray:
    """Return the procedure's radial axis (`0.0001 m` per radial bin)."""
    if n_bins < 0:
        raise ValueError("n_bins must be non-negative")
    return np.arange(n_bins, dtype=float) * constants.source_radial_bin_m * 1e3


def calibrated_radius_axis_mm(n_bins: int, pixel_size_mm: float = 0.2) -> np.ndarray:
    """Return the image-calibrated radial axis used in the validated model."""
    if n_bins < 0 or pixel_size_mm <= 0:
        raise ValueError("invalid radial-axis settings")
    return np.arange(n_bins, dtype=float) * pixel_size_mm


def source_divergence_angle_from_panel(
    *, constants: HistoricalProcedureConstants = HISTORICAL_CONSTANTS
) -> float:
    """Return the angle initially calculated by the Historical dashboard."""
    return float(
        np.arctan(
            (constants.source_downstream_radius_value - constants.source_upstream_radius_value)
            / constants.source_separation_value
        )
    )


def source_exact_radius_scale(
    initial_radius: np.ndarray | float,
    z_m: np.ndarray | float,
    *,
    radius_reference_value: float = HISTORICAL_CONSTANTS.source_upstream_radius_value,
    active_divergence_value: float = HISTORICAL_CONSTANTS.source_active_divergence_value,
) -> np.ndarray | float:
    """Reproduce the active IPF radius expression exactly.

    The source expression is
    `r_f=(1+((0.4*100-z*100)/R1)*tan(angle))*r_i`.
    It is intentionally kept separate because its unit convention and the active
    `angle=0.120` override do not match dissertation Eq. 5.16.
    """
    radius, z = np.broadcast_arrays(
        np.asarray(initial_radius, dtype=float), np.asarray(z_m, dtype=float)
    )
    result = (
        1.0
        + (((0.4 * 100.0) - z * 100.0) / radius_reference_value) * np.tan(active_divergence_value)
    ) * radius
    return float(result) if result.ndim == 0 else result


def thesis_radius_scale(
    initial_radius_mm: np.ndarray | float,
    z_mm: np.ndarray | float,
    *,
    upstream_radius_mm: float = 3.31,
    divergence_angle_rad: float = 0.0021,
    upstream_z_mm: float = 400.0,
) -> np.ndarray | float:
    """Implement dissertation Eq. 5.16 in consistent millimetres."""
    radius, z = np.broadcast_arrays(
        np.asarray(initial_radius_mm, dtype=float), np.asarray(z_mm, dtype=float)
    )
    result = radius * (
        1.0 + ((upstream_z_mm - z) / upstream_radius_mm) * np.tan(divergence_angle_rad)
    )
    return float(result) if result.ndim == 0 else result


def _atan_ratio(vy: float, vx: float) -> float:
    """Match Historical's `atan(vy/vx)` expression without quadrant correction."""
    ratio = np.copysign(np.inf, vy if vy != 0.0 else 1.0) if vx == 0.0 else vy / vx
    return float(np.arctan(ratio))


def source_guiding_center_mm(
    position_mm: np.ndarray,
    velocity_m_s: np.ndarray,
    field_t_at_birth: float,
) -> np.ndarray:
    """Reproduce the source's initial guiding-center coordinate expression."""
    position = np.asarray(position_mm, dtype=float)
    velocity = np.asarray(velocity_m_s, dtype=float)
    if position.shape != (3,) or velocity.shape != (3,):
        raise ValueError("position and velocity must have shape (3,)")
    if field_t_at_birth <= 0 or not np.isfinite(field_t_at_birth):
        raise ValueError("field_t_at_birth must be positive and finite")
    v_perp = float(np.hypot(velocity[0], velocity[1]))
    radius_m = (
        PHYSICAL_CONSTANTS.proton_mass_kg
        * v_perp
        / (PHYSICAL_CONSTANTS.proton_charge_c * field_t_at_birth)
    )
    angle = _atan_ratio(float(velocity[1]), float(velocity[0]))
    result = position.copy()
    result[0] += radius_m * 1e3 * np.sin(angle)
    result[1] -= radius_m * 1e3 * np.cos(angle)
    return result


def source_classical_kinetic_energy_ev(velocity_m_s: np.ndarray) -> float:
    velocity = np.asarray(velocity_m_s, dtype=float)
    return float(
        0.5
        * PHYSICAL_CONSTANTS.proton_mass_kg
        * np.dot(velocity, velocity)
        / PHYSICAL_CONSTANTS.proton_charge_c
    )


def source_exact_trajectory(
    position_mm: np.ndarray,
    velocity_m_s: np.ndarray,
    field: FieldLike,
    potential: PotentialLike,
    well: WellGeometry,
    *,
    z_min_mm: float = 0.0,
    z_max_mm: float = 400.0,
    time_step_multiplier: float = HISTORICAL_CONSTANTS.time_step_cyclotron_multiplier,
    max_steps: int = 1_000_000,
) -> TrajectoryResult:
    """Port the supplied Historical guiding-center loop as literally as practical.

    This reproduces the source's two-reflection definition of trapping, its
    birth-region escape conditions, its time step `dt = multiplier * T_c`, and
    its non-quadrant-aware guiding-center initialization. It does not reproduce
    Historical's proprietary random-number sequence because the random values are
    already supplied as function inputs.
    """
    position = np.asarray(position_mm, dtype=float)
    velocity = np.asarray(velocity_m_s, dtype=float)
    try:
        b_birth = float(field.magnitude_t(position))
        gc = source_guiding_center_mm(position, velocity, b_birth)
        b_gc = float(field.magnitude_t(gc))
        phi0 = float(potential.value_v(gc))
    except (ValueError, IndexError, FloatingPointError) as exc:
        return TrajectoryResult(
            TrajectoryStatus.INVALID,
            False,
            False,
            0,
            0,
            np.nan,
            f"source initialization failed: {exc}",
        )
    if b_birth <= 0 or b_gc <= 0:
        return TrajectoryResult(
            TrajectoryStatus.INVALID, False, False, 0, 0, np.nan, "non-positive field"
        )

    v_perp = float(np.hypot(velocity[0], velocity[1]))
    transverse_ev = (
        0.5 * PHYSICAL_CONSTANTS.proton_mass_kg * v_perp**2 / PHYSICAL_CONSTANTS.proton_charge_c
    )
    longitudinal_ev = (
        0.5
        * PHYSICAL_CONSTANTS.proton_mass_kg
        * float(velocity[2]) ** 2
        / PHYSICAL_CONSTANTS.proton_charge_c
    )
    total_energy_ev = transverse_ev + longitudinal_ev + phi0
    magnetic_moment_j_per_t = PHYSICAL_CONSTANTS.proton_mass_kg * v_perp**2 / (2.0 * b_gc)
    cyclotron_period_s = (
        2.0
        * np.pi
        * PHYSICAL_CONSTANTS.proton_mass_kg
        / (PHYSICAL_CONSTANTS.proton_charge_c * b_birth)
    )
    dt_s = time_step_multiplier * cyclotron_period_s
    vz = float(velocity[2])
    birth_z = float(gc[2])
    point = gc.copy()
    previous_point = point.copy()
    previous_vz = vz
    reflections = 0
    minimum_parallel_ev = longitudinal_ev
    reflected_upstream = False
    reflected_downstream = False

    # Source-immediate escape rules for protons born outside the end regions.
    if birth_z < well.mirror_low_mm and vz < 0:
        return TrajectoryResult(
            TrajectoryStatus.ESCAPED_DOWNSTREAM,
            False,
            False,
            0,
            0,
            minimum_parallel_ev,
            "Historical source rule: born downstream of mirror with negative vz",
        )
    if birth_z > well.door_high_mm and vz > 0:
        return TrajectoryResult(
            TrajectoryStatus.ESCAPED_UPSTREAM,
            False,
            False,
            0,
            0,
            minimum_parallel_ev,
            "Historical source rule: born upstream of door with positive vz",
        )

    for step in range(1, max_steps + 1):
        if not (z_min_mm < point[2] < z_max_mm):
            status = (
                TrajectoryStatus.ESCAPED_UPSTREAM
                if point[2] >= z_max_mm
                else TrajectoryStatus.ESCAPED_DOWNSTREAM
            )
            return TrajectoryResult(
                status,
                reflected_upstream,
                reflected_downstream,
                step,
                step,
                minimum_parallel_ev,
                "Historical source loop left the 0–400 mm domain",
            )
        previous_point = point.copy()
        previous_vz = vz
        final_z = float(point[2] + dt_s * vz * 1e3)
        if final_z <= z_min_mm or final_z >= z_max_mm:
            status = (
                TrajectoryStatus.ESCAPED_UPSTREAM
                if final_z >= z_max_mm
                else TrajectoryStatus.ESCAPED_DOWNSTREAM
            )
            return TrajectoryResult(
                status,
                reflected_upstream,
                reflected_downstream,
                step,
                step,
                minimum_parallel_ev,
                "untrapped: crossed the modeled axial boundary",
            )
        try:

            def slopes(
                p: np.ndarray,
                longitudinal_velocity: float = vz,
            ) -> tuple[float, float]:
                bx, by, bz = np.asarray(field.vector_t(p), dtype=float)
                if not np.all(np.isfinite((bx, by, bz))) or abs(bz) < 1e-15:
                    raise ValueError("invalid B interpolation or Bz≈0")
                return (
                    float(bx / bz * longitudinal_velocity),
                    float(by / bz * longitudinal_velocity),
                )

            k1x, k1y = slopes(point)
            p2 = point + np.array(
                [0.5 * dt_s * k1x * 1e3, 0.5 * dt_s * k1y * 1e3, 0.5 * dt_s * vz * 1e3]
            )
            k2x, k2y = slopes(p2)
            p3 = point + np.array(
                [0.5 * dt_s * k2x * 1e3, 0.5 * dt_s * k2y * 1e3, 0.5 * dt_s * vz * 1e3]
            )
            k3x, k3y = slopes(p3)
            p4 = point + np.array([dt_s * k3x * 1e3, dt_s * k3y * 1e3, dt_s * vz * 1e3])
            k4x, k4y = slopes(p4)
            candidate = point.copy()
            candidate[0] += dt_s * (k1x + 2.0 * k2x + 2.0 * k3x + k4x) / 6.0 * 1e3
            candidate[1] += dt_s * (k1y + 2.0 * k2y + 2.0 * k3y + k4y) / 6.0 * 1e3
            candidate[2] += dt_s * vz * 1e3
            phi = float(potential.value_v(candidate))
            bmag = float(field.magnitude_t(candidate))
        except (ValueError, IndexError, FloatingPointError) as exc:
            return TrajectoryResult(
                TrajectoryStatus.INVALID,
                reflected_upstream,
                reflected_downstream,
                step,
                step,
                minimum_parallel_ev,
                f"source integration failed: {exc}",
            )

        total_kinetic_ev = total_energy_ev - phi
        transverse_ev = magnetic_moment_j_per_t * bmag / PHYSICAL_CONSTANTS.proton_charge_c
        parallel_ev = total_kinetic_ev - transverse_ev
        minimum_parallel_ev = min(minimum_parallel_ev, parallel_ev)

        if parallel_ev < 0.0:
            reflections += 1
            point = previous_point
            vz = -previous_vz
            if previous_vz > 0:
                reflected_upstream = True
            else:
                reflected_downstream = True
            if reflections >= 2:
                return TrajectoryResult(
                    TrajectoryStatus.TRAPPED,
                    reflected_upstream,
                    reflected_downstream,
                    step,
                    step,
                    minimum_parallel_ev,
                    "Historical source rule: two reflections",
                )
            if birth_z < well.mirror_low_mm and velocity[2] > 0:
                return TrajectoryResult(
                    TrajectoryStatus.ESCAPED_DOWNSTREAM,
                    reflected_upstream,
                    reflected_downstream,
                    step,
                    step,
                    minimum_parallel_ev,
                    "Historical source rule: outside-mirror birth escaped after first reflection",
                )
            if birth_z > well.door_high_mm and velocity[2] < 0:
                return TrajectoryResult(
                    TrajectoryStatus.ESCAPED_UPSTREAM,
                    reflected_upstream,
                    reflected_downstream,
                    step,
                    step,
                    minimum_parallel_ev,
                    "Historical source rule: outside-door birth escaped after first reflection",
                )
            continue

        speed = float(
            np.sqrt(
                2.0
                * parallel_ev
                * PHYSICAL_CONSTANTS.proton_charge_c
                / PHYSICAL_CONSTANTS.proton_mass_kg
            )
        )
        vz = np.copysign(speed, previous_vz)
        point = candidate

        if well.mirror_low_mm < birth_z < well.door_high_mm:
            if point[2] < well.mirror_low_mm:
                return TrajectoryResult(
                    TrajectoryStatus.ESCAPED_DOWNSTREAM,
                    reflected_upstream,
                    reflected_downstream,
                    step,
                    step,
                    minimum_parallel_ev,
                    "Historical source rule: escaped through mirror",
                )
            if point[2] > well.door_high_mm:
                return TrajectoryResult(
                    TrajectoryStatus.ESCAPED_UPSTREAM,
                    reflected_upstream,
                    reflected_downstream,
                    step,
                    step,
                    minimum_parallel_ev,
                    "Historical source rule: escaped through door",
                )

    return TrajectoryResult(
        TrajectoryStatus.INVALID,
        reflected_upstream,
        reflected_downstream,
        max_steps,
        max_steps,
        minimum_parallel_ev,
        "Historical source compatibility loop reached max_steps",
    )
