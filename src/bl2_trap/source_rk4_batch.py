"""Batched implementation of the Chapter 5 guiding-center RK4 transport.

The equations and stopping rules match the scalar source-faithful implementation,
but field and potential interpolation are performed for many protons at once. This
changes execution speed, not the physical model.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .constants import PHYSICAL_CONSTANTS
from .geometry import WellGeometry
from .trajectory import FieldLike, PotentialLike, TrajectoryStatus


@dataclass(frozen=True, slots=True)
class SourceRK4BatchResult:
    status: np.ndarray
    guiding_center_mm: np.ndarray
    minimum_parallel_energy_ev: np.ndarray
    reflected_upstream: np.ndarray
    reflected_downstream: np.ndarray
    steps: np.ndarray
    messages: np.ndarray
    spatially_completed: np.ndarray
    last_position_mm: np.ndarray
    max_abs_xy_mm: np.ndarray
    field_exit_stage: np.ndarray


def _spatial_rk4_step(point_mm: np.ndarray, dz_mm: float, field: FieldLike) -> np.ndarray:
    """Advance one magnetic-field-line step using ``dx/dz`` and ``dy/dz``.

    This is used only to resolve the measure-zero, nearly stationary axial starts
    that cannot cover a macroscopic distance in a practical number of equal-time
    RK4 steps. It follows the same field line and conserved-energy equations as
    Chapter 5; it is not a selectable trajectory engine.
    """

    def slope(point: np.ndarray) -> np.ndarray:
        vector = np.asarray(field.vector_t(point), dtype=float)
        if vector.shape != (3,) or not np.all(np.isfinite(vector)) or abs(vector[2]) < 1e-15:
            raise ValueError("invalid field-line slope")
        return vector[:2] / vector[2]

    point = np.asarray(point_mm, dtype=float)
    k1 = slope(point)
    p2 = point + np.array([0.5 * dz_mm * k1[0], 0.5 * dz_mm * k1[1], 0.5 * dz_mm])
    k2 = slope(p2)
    p3 = point + np.array([0.5 * dz_mm * k2[0], 0.5 * dz_mm * k2[1], 0.5 * dz_mm])
    k3 = slope(p3)
    p4 = point + np.array([dz_mm * k3[0], dz_mm * k3[1], dz_mm])
    k4 = slope(p4)
    return point + np.array(
        [
            dz_mm * (k1[0] + 2.0 * k2[0] + 2.0 * k3[0] + k4[0]) / 6.0,
            dz_mm * (k1[1] + 2.0 * k2[1] + 2.0 * k3[1] + k4[1]) / 6.0,
            dz_mm,
        ]
    )


def _spatial_barrier(
    start_mm: np.ndarray,
    direction: int,
    total_energy_ev: float,
    magnetic_moment_j_per_t: float,
    field: FieldLike,
    potential: PotentialLike,
    *,
    z_min_mm: float,
    z_max_mm: float,
    step_mm: float,
) -> bool | None:
    """Return ``True`` for a turning barrier, ``False`` for an open end.

    ``None`` is reserved for a genuine interpolation/domain failure.
    """
    point = np.asarray(start_mm, dtype=float).copy()
    dz = float(direction) * abs(step_mm)
    maximum_steps = int(np.ceil((z_max_mm - z_min_mm) / abs(dz))) + 2
    for _ in range(maximum_steps):
        next_z = point[2] + dz
        if next_z <= z_min_mm or next_z >= z_max_mm:
            return False
        try:
            candidate = _spatial_rk4_step(point, dz, field)
            if not bool(_contains(field, candidate[None, :])[0]) or not bool(
                _contains(potential, candidate[None, :])[0]
            ):
                return None
            phi = float(potential.value_v(candidate))
            bmag = float(field.magnitude_t(candidate))
            parallel_ev = (
                total_energy_ev
                - phi
                - magnetic_moment_j_per_t * bmag / PHYSICAL_CONSTANTS.proton_charge_c
            )
        except (ValueError, IndexError, FloatingPointError):
            return None
        if not np.isfinite(parallel_ev):
            return None
        if parallel_ev < 0.0:
            return True
        point = candidate
    return None


def _resolve_stationary_event(
    start_mm: np.ndarray,
    initial_vz_m_s: float,
    total_energy_ev: float,
    magnetic_moment_j_per_t: float,
    field: FieldLike,
    potential: PotentialLike,
    *,
    z_min_mm: float,
    z_max_mm: float,
) -> tuple[str, str] | None:
    grid = getattr(potential, "z_mm", None)
    if grid is not None and np.asarray(grid).size > 1:
        step_mm = min(0.1, 0.5 * float(np.min(np.diff(np.asarray(grid, dtype=float)))))
    else:
        step_mm = 0.1
    downstream = _spatial_barrier(
        start_mm,
        -1,
        total_energy_ev,
        magnetic_moment_j_per_t,
        field,
        potential,
        z_min_mm=z_min_mm,
        z_max_mm=z_max_mm,
        step_mm=step_mm,
    )
    upstream = _spatial_barrier(
        start_mm,
        +1,
        total_energy_ev,
        magnetic_moment_j_per_t,
        field,
        potential,
        z_min_mm=z_min_mm,
        z_max_mm=z_max_mm,
        step_mm=step_mm,
    )
    if downstream is None or upstream is None:
        return None
    message = "resolved by conserved-energy field-line check for a near-stationary RK4 start"
    if downstream and upstream:
        return TrajectoryStatus.TRAPPED.value, message
    if downstream and not upstream:
        return TrajectoryStatus.ESCAPED_UPSTREAM.value, message
    if upstream and not downstream:
        return TrajectoryStatus.ESCAPED_DOWNSTREAM.value, message
    status = (
        TrajectoryStatus.ESCAPED_UPSTREAM.value
        if initial_vz_m_s >= 0.0
        else TrajectoryStatus.ESCAPED_DOWNSTREAM.value
    )
    return status, message


def _contains(obj: object, points: np.ndarray) -> np.ndarray:
    method = getattr(obj, "contains", None)
    if method is None:
        return np.ones(points.shape[0], dtype=bool)
    return np.asarray(method(points), dtype=bool)


def _field_vectors(field: FieldLike, points: np.ndarray) -> np.ndarray:
    values = np.asarray(field.vector_t(points), dtype=float)
    if values.shape != points.shape:
        raise ValueError("magnetic field returned an unexpected vector shape")
    return values


def _field_magnitudes(field: FieldLike, points: np.ndarray) -> np.ndarray:
    values = np.asarray(field.magnitude_t(points), dtype=float)
    if values.shape != (points.shape[0],):
        raise ValueError("magnetic field returned an unexpected magnitude shape")
    return values


def _potential_values(potential: PotentialLike, points: np.ndarray) -> np.ndarray:
    values = np.asarray(potential.value_v(points), dtype=float)
    if values.shape != (points.shape[0],):
        raise ValueError("electrostatic potential returned an unexpected shape")
    return values


def source_guiding_centers(
    positions_mm: np.ndarray,
    velocities_m_s: np.ndarray,
    field_t_at_birth: np.ndarray,
) -> np.ndarray:
    """Return the Chapter 5 guiding centers for an axial birth field.

    Equation 5.22 is evaluated in its quadrant-safe vector form.  For a positive
    axial field this is ``x_gc=x+m*vy/(qB)`` and
    ``y_gc=y-m*vx/(qB)``.  The older ``atan(vy/vx)`` transcription is retained
    only in :mod:`bl2_trap.historical_legacy` for forensic source comparison.
    """
    positions = np.asarray(positions_mm, dtype=float)
    velocities = np.asarray(velocities_m_s, dtype=float)
    field = np.asarray(field_t_at_birth, dtype=float)
    if positions.shape != velocities.shape or positions.ndim != 2 or positions.shape[1] != 3:
        raise ValueError("positions_mm and velocities_m_s must have shape (N, 3)")
    if field.shape != (positions.shape[0],) or np.any(~np.isfinite(field)) or np.any(field <= 0):
        raise ValueError("field_t_at_birth must contain one positive finite value per event")
    scale_mm = (
        1e3 * PHYSICAL_CONSTANTS.proton_mass_kg / (PHYSICAL_CONSTANTS.proton_charge_c * field)
    )
    centers = positions.copy()
    centers[:, 0] += scale_mm * velocities[:, 1]
    centers[:, 1] -= scale_mm * velocities[:, 0]
    return centers


def _check_stage(field, coords, stage, good, indices, field_exit, local_peak):
    """Record only the first unsupported field query for each active row."""
    inside = _contains(field, coords)
    outside = good & ~inside
    if outside.any():
        field_exit[indices[outside]] = stage
    np.fmax(local_peak, np.maximum(np.abs(coords[:, 0]), np.abs(coords[:, 1])), out=local_peak)
    return inside


def run_source_rk4_batch(
    positions_mm: np.ndarray,
    velocities_m_s: np.ndarray,
    field: FieldLike,
    potential: PotentialLike,
    well: WellGeometry,
    *,
    z_min_mm: float = 0.0,
    z_max_mm: float = 400.0,
    time_step_multiplier: float = 5.0,
    max_steps: int = 100_000,
    allow_spatial_completion: bool = False,
) -> SourceRK4BatchResult:
    """Transport a fixed event population with the thesis RK4 equations."""
    positions = np.asarray(positions_mm, dtype=float)
    velocities = np.asarray(velocities_m_s, dtype=float)
    if positions.shape != velocities.shape or positions.ndim != 2 or positions.shape[1] != 3:
        raise ValueError("positions and velocities must both have shape (N, 3)")
    if time_step_multiplier <= 0 or max_steps <= 0:
        raise ValueError("time_step_multiplier and max_steps must be positive")

    n = positions.shape[0]
    status = np.full(n, TrajectoryStatus.INVALID.value, dtype=object)
    messages = np.full(n, "numerical initialization failure", dtype=object)
    guiding_center = np.full_like(positions, np.nan)
    minimum_parallel = np.full(n, np.nan)
    reflected_upstream = np.zeros(n, dtype=bool)
    reflected_downstream = np.zeros(n, dtype=bool)
    steps_taken = np.zeros(n, dtype=int)
    spatially_completed = np.zeros(n, dtype=bool)
    point = np.full_like(positions, np.nan)
    peak = np.full(n, np.nan)
    # 0 = supported, 1 = birth, 2 = center, 3/4/5 = k2/k3/k4, 6 = endpoint
    field_exit = np.zeros(n, dtype=np.uint8)
    reflections = np.zeros(n, dtype=np.int8)

    finite_inputs = np.all(np.isfinite(positions), axis=1) & np.all(np.isfinite(velocities), axis=1)
    inside_birth_field = _contains(field, positions)
    messages[~finite_inputs] = "numerical failure: non-finite birth position or velocity"
    messages[finite_inputs & ~inside_birth_field] = (
        "numerical failure: birth vertex outside the magnetic-field grid"
    )
    field_exit[finite_inputs & ~inside_birth_field] = 1
    valid = finite_inputs & inside_birth_field
    indices = np.flatnonzero(valid)
    if not indices.size:
        return SourceRK4BatchResult(
            status,
            guiding_center,
            minimum_parallel,
            reflected_upstream,
            reflected_downstream,
            steps_taken,
            messages,
            spatially_completed,
            point,
            peak,
            field_exit,
        )

    b_birth_local = _field_magnitudes(field, positions[indices])
    good = np.isfinite(b_birth_local) & (b_birth_local > 0.0)
    messages[indices[~good]] = "numerical failure: non-positive birth magnetic field"
    valid[indices[~good]] = False
    indices = indices[good]
    b_birth = np.full(n, np.nan)
    b_birth[indices] = b_birth_local[good]
    if not indices.size:
        return SourceRK4BatchResult(
            status,
            guiding_center,
            minimum_parallel,
            reflected_upstream,
            reflected_downstream,
            steps_taken,
            messages,
            spatially_completed,
            point,
            peak,
            field_exit,
        )

    guiding_center[indices] = source_guiding_centers(
        positions[indices], velocities[indices], b_birth[indices]
    )
    inside = _contains(field, guiding_center[indices])
    field_exit[indices[~inside]] = 2
    good = inside & _contains(potential, guiding_center[indices])
    messages[indices[~good]] = (
        "numerical failure: initial guiding center outside the field/potential grid"
    )
    valid[indices[~good]] = False
    indices = indices[good]
    if not indices.size:
        return SourceRK4BatchResult(
            status,
            guiding_center,
            minimum_parallel,
            reflected_upstream,
            reflected_downstream,
            steps_taken,
            messages,
            spatially_completed,
            point,
            peak,
            field_exit,
        )

    b_gc_local = _field_magnitudes(field, guiding_center[indices])
    phi0_local = _potential_values(potential, guiding_center[indices])
    good = np.isfinite(b_gc_local) & (b_gc_local > 0.0) & np.isfinite(phi0_local)
    messages[indices[~good]] = "numerical failure: non-finite initial field or potential"
    valid[indices[~good]] = False
    indices = indices[good]
    b_gc = np.full(n, np.nan)
    phi0 = np.full(n, np.nan)
    b_gc[indices] = b_gc_local[good]
    phi0[indices] = phi0_local[good]
    if not indices.size:
        return SourceRK4BatchResult(
            status,
            guiding_center,
            minimum_parallel,
            reflected_upstream,
            reflected_downstream,
            steps_taken,
            messages,
            spatially_completed,
            point,
            peak,
            field_exit,
        )

    v_perp_sq = velocities[:, 0] ** 2 + velocities[:, 1] ** 2
    kinetic_ev = (
        0.5
        * PHYSICAL_CONSTANTS.proton_mass_kg
        * np.sum(velocities**2, axis=1)
        / PHYSICAL_CONSTANTS.proton_charge_c
    )
    longitudinal_ev = (
        0.5
        * PHYSICAL_CONSTANTS.proton_mass_kg
        * velocities[:, 2] ** 2
        / PHYSICAL_CONSTANTS.proton_charge_c
    )
    total_energy_ev = kinetic_ev + phi0
    magnetic_moment_j_per_t = PHYSICAL_CONSTANTS.proton_mass_kg * v_perp_sq / (2.0 * b_gc)
    cyclotron_period_s = (
        2.0
        * np.pi
        * PHYSICAL_CONSTANTS.proton_mass_kg
        / (PHYSICAL_CONSTANTS.proton_charge_c * b_birth)
    )
    dt_s = time_step_multiplier * cyclotron_period_s
    minimum_parallel[indices] = longitudinal_ev[indices]

    point[valid] = guiding_center[valid]
    peak[valid] = np.max(np.abs(point[valid, :2]), axis=1)
    vz = velocities[:, 2].copy()
    birth_z = guiding_center[:, 2].copy()
    active = valid.copy()
    status[active] = "active"
    messages[active] = ""

    immediate_downstream = active & (birth_z < well.mirror_low_mm) & (vz < 0.0)
    immediate_upstream = active & (birth_z > well.door_high_mm) & (vz > 0.0)
    status[immediate_downstream] = TrajectoryStatus.ESCAPED_DOWNSTREAM.value
    status[immediate_upstream] = TrajectoryStatus.ESCAPED_UPSTREAM.value
    messages[immediate_downstream | immediate_upstream] = "untrapped at birth"
    active[immediate_downstream | immediate_upstream] = False

    # Exceptionally small axial velocities can require millions of equal-time
    # steps merely to reach the first voltage boundary. Detect only events whose
    # ballistic displacement over the entire RK4 budget is below one potential
    # grid interval, then complete their classification along the same field line
    # with the same conserved energy. This is an RK4 completion path, not a second
    # user-selectable trajectory model.
    z_grid = np.asarray(getattr(potential, "z_mm", np.array([0.0, 0.1])), dtype=float)
    z_resolution_mm = float(np.min(np.diff(z_grid))) if z_grid.size > 1 else 0.1
    if allow_spatial_completion:
        stationary = active & (np.abs(vz) * dt_s * max_steps * 1e3 < z_resolution_mm)
        for index in np.flatnonzero(stationary):
            resolved = _resolve_stationary_event(
                guiding_center[index],
                velocities[index, 2],
                total_energy_ev[index],
                magnetic_moment_j_per_t[index],
                field,
                potential,
                z_min_mm=z_min_mm,
                z_max_mm=z_max_mm,
            )
            if resolved is not None:
                status[index], messages[index] = resolved
                spatially_completed[index] = True
                active[index] = False

    for step in range(1, max_steps + 1):
        indices = np.flatnonzero(active)
        if not indices.size:
            break
        previous_point = point[indices].copy()
        previous_vz = vz[indices].copy()
        final_z = previous_point[:, 2] + dt_s[indices] * previous_vz * 1e3

        exits_downstream = final_z <= z_min_mm
        exits_upstream = final_z >= z_max_mm
        exits = exits_downstream | exits_upstream
        # Integrate the last fraction of a step, including its transverse motion.
        dt = dt_s[indices].copy()
        if exits.any():
            boundary = np.where(exits_downstream[exits], z_min_mm, z_max_mm)
            distance = boundary - previous_point[exits, 2]
            dt[exits] = np.divide(
                distance,
                1e3 * previous_vz[exits],
                out=np.zeros_like(distance),
                where=previous_vz[exits] != 0,
            )

        local_peak = peak[indices]

        try:
            b1 = _field_vectors(field, previous_point)
            good = np.all(np.isfinite(b1), axis=1) & (np.abs(b1[:, 2]) > 1e-15)
            k1x = dt * (b1[:, 0] / b1[:, 2]) * previous_vz
            k1y = dt * (b1[:, 1] / b1[:, 2]) * previous_vz

            p2 = previous_point + np.column_stack(
                (0.5e3 * k1x, 0.5e3 * k1y, 0.5e3 * dt * previous_vz)
            )
            good &= _check_stage(field, p2, 3, good, indices, field_exit, local_peak)
            b2 = np.full_like(b1, np.nan)
            good_indices = np.flatnonzero(good)
            if good_indices.size:
                b2[good_indices] = _field_vectors(field, p2[good_indices])
            good &= np.all(np.isfinite(b2), axis=1) & (np.abs(b2[:, 2]) > 1e-15)
            k2x = dt * (b2[:, 0] / b2[:, 2]) * previous_vz
            k2y = dt * (b2[:, 1] / b2[:, 2]) * previous_vz

            p3 = previous_point + np.column_stack(
                (0.5e3 * k2x, 0.5e3 * k2y, 0.5e3 * dt * previous_vz)
            )
            good &= _check_stage(field, p3, 4, good, indices, field_exit, local_peak)
            b3 = np.full_like(b1, np.nan)
            good_indices = np.flatnonzero(good)
            if good_indices.size:
                b3[good_indices] = _field_vectors(field, p3[good_indices])
            good &= np.all(np.isfinite(b3), axis=1) & (np.abs(b3[:, 2]) > 1e-15)
            k3x = dt * (b3[:, 0] / b3[:, 2]) * previous_vz
            k3y = dt * (b3[:, 1] / b3[:, 2]) * previous_vz

            p4 = previous_point + np.column_stack((1e3 * k3x, 1e3 * k3y, 1e3 * dt * previous_vz))
            if exits.any():
                p4[exits, 2] = boundary
            good &= _check_stage(field, p4, 5, good, indices, field_exit, local_peak)
            b4 = np.full_like(b1, np.nan)
            good_indices = np.flatnonzero(good)
            if good_indices.size:
                b4[good_indices] = _field_vectors(field, p4[good_indices])
            good &= np.all(np.isfinite(b4), axis=1) & (np.abs(b4[:, 2]) > 1e-15)
            k4x = dt * (b4[:, 0] / b4[:, 2]) * previous_vz
            k4y = dt * (b4[:, 1] / b4[:, 2]) * previous_vz

            candidate = previous_point.copy()
            candidate[:, 0] += 1e3 * (k1x + 2.0 * k2x + 2.0 * k3x + k4x) / 6.0
            candidate[:, 1] += 1e3 * (k1y + 2.0 * k2y + 2.0 * k3y + k4y) / 6.0
            candidate[:, 2] += 1e3 * dt * previous_vz
            if exits.any():
                candidate[exits, 2] = boundary
            good &= _check_stage(
                field, candidate, 6, good, indices, field_exit, local_peak
            ) & _contains(potential, candidate)
            peak[indices] = local_peak
        except (ValueError, IndexError, FloatingPointError):
            good = np.zeros(indices.size, dtype=bool)
            candidate = previous_point.copy()

        failed = indices[~good]
        if failed.size:
            status[failed] = TrajectoryStatus.INVALID.value
            messages[failed] = (
                "numerical failure: field or potential interpolation left its radial domain"
            )
            steps_taken[failed] = step
            active[failed] = False
        if exits.any():
            reached = exits & good
            exiting = indices[reached]
            status[indices[exits_downstream & good]] = TrajectoryStatus.ESCAPED_DOWNSTREAM.value
            status[indices[exits_upstream & good]] = TrajectoryStatus.ESCAPED_UPSTREAM.value
            messages[exiting] = "untrapped: reached the modeled axial boundary"
            steps_taken[exiting] = step
            point[exiting] = candidate[reached]
            active[exiting] = False
            good[reached] = False
        indices = indices[good]
        candidate = candidate[good]
        previous_point = previous_point[good]
        previous_vz = previous_vz[good]
        if not indices.size:
            continue

        try:
            phi = _potential_values(potential, candidate)
            bmag = _field_magnitudes(field, candidate)
            parallel_ev = (
                total_energy_ev[indices]
                - phi
                - magnetic_moment_j_per_t[indices] * bmag / PHYSICAL_CONSTANTS.proton_charge_c
            )
        except (ValueError, IndexError, FloatingPointError):
            parallel_ev = np.full(indices.size, np.nan)
        finite = np.isfinite(parallel_ev)
        failed = indices[~finite]
        if failed.size:
            status[failed] = TrajectoryStatus.INVALID.value
            messages[failed] = "numerical failure: non-finite longitudinal energy"
            steps_taken[failed] = step
            active[failed] = False
        indices = indices[finite]
        candidate = candidate[finite]
        previous_point = previous_point[finite]
        previous_vz = previous_vz[finite]
        parallel_ev = parallel_ev[finite]
        if not indices.size:
            continue

        minimum_parallel[indices] = np.minimum(minimum_parallel[indices], parallel_ev)
        reflected = parallel_ev < 0.0
        reflected_indices = indices[reflected]
        if reflected_indices.size:
            previous_reflected_vz = previous_vz[reflected]
            point[reflected_indices] = previous_point[reflected]
            vz[reflected_indices] = -previous_reflected_vz
            reflected_upstream[reflected_indices] |= previous_reflected_vz > 0.0
            reflected_downstream[reflected_indices] |= previous_reflected_vz < 0.0
            reflections[reflected_indices] += 1
            steps_taken[reflected_indices] = step

            trapped = reflected_indices[
                reflected_upstream[reflected_indices] & reflected_downstream[reflected_indices]
            ]
            if trapped.size:
                status[trapped] = TrajectoryStatus.TRAPPED.value
                messages[trapped] = "trapped after verified upstream and downstream RK4 reflections"
                active[trapped] = False
            one_reflection = reflected_indices[reflections[reflected_indices] == 1]
            if one_reflection.size:
                escapes_after_mirror = one_reflection[
                    (birth_z[one_reflection] < well.mirror_low_mm)
                    & (velocities[one_reflection, 2] > 0.0)
                ]
                escapes_after_door = one_reflection[
                    (birth_z[one_reflection] > well.door_high_mm)
                    & (velocities[one_reflection, 2] < 0.0)
                ]
                status[escapes_after_mirror] = TrajectoryStatus.ESCAPED_DOWNSTREAM.value
                status[escapes_after_door] = TrajectoryStatus.ESCAPED_UPSTREAM.value
                messages[escapes_after_mirror] = "untrapped after one RK4 reflection"
                messages[escapes_after_door] = "untrapped after one RK4 reflection"
                active[escapes_after_mirror] = False
                active[escapes_after_door] = False

        continuing = ~reflected
        continuing_indices = indices[continuing]
        if continuing_indices.size:
            continuing_energy = parallel_ev[continuing]
            speed = np.sqrt(
                2.0
                * continuing_energy
                * PHYSICAL_CONSTANTS.proton_charge_c
                / PHYSICAL_CONSTANTS.proton_mass_kg
            )
            vz[continuing_indices] = np.copysign(speed, previous_vz[continuing])
            point[continuing_indices] = candidate[continuing]
            steps_taken[continuing_indices] = step
            born_inside = (birth_z[continuing_indices] > well.mirror_low_mm) & (
                birth_z[continuing_indices] < well.door_high_mm
            )
            escapes_downstream = continuing_indices[
                born_inside & (point[continuing_indices, 2] < well.mirror_low_mm)
            ]
            escapes_upstream = continuing_indices[
                born_inside & (point[continuing_indices, 2] > well.door_high_mm)
            ]
            status[escapes_downstream] = TrajectoryStatus.ESCAPED_DOWNSTREAM.value
            status[escapes_upstream] = TrajectoryStatus.ESCAPED_UPSTREAM.value
            messages[escapes_downstream] = "untrapped through an end region"
            messages[escapes_upstream] = "untrapped through an end region"
            active[escapes_downstream] = False
            active[escapes_upstream] = False

    remaining = np.flatnonzero(active)
    for index in remaining:
        if not allow_spatial_completion:
            status[index] = TrajectoryStatus.INVALID.value
            messages[index] = "numerical failure: equal-time RK4 reached max_steps"
            steps_taken[index] = max_steps
            continue
        resolved = _resolve_stationary_event(
            guiding_center[index],
            velocities[index, 2],
            total_energy_ev[index],
            magnetic_moment_j_per_t[index],
            field,
            potential,
            z_min_mm=z_min_mm,
            z_max_mm=z_max_mm,
        )
        if resolved is None:
            status[index] = TrajectoryStatus.INVALID.value
            messages[index] = "numerical failure: RK4 step limit and spatial completion both failed"
        else:
            status[index], messages[index] = resolved
            spatially_completed[index] = True
        steps_taken[index] = max_steps

    return SourceRK4BatchResult(
        status,
        guiding_center,
        minimum_parallel,
        reflected_upstream,
        reflected_downstream,
        steps_taken,
        messages,
        spatially_completed,
        point,
        peak,
        field_exit,
    )
