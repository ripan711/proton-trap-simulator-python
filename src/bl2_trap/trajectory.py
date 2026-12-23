"""Guiding-center initialization and proton trapping classification.

Two initialization conventions are available.  ``thesis_legacy`` follows the
coordinate-level equations printed in the dissertation and is the default for
reproduction.  ``local_field_vector`` is a vectorial generalization included as
an explicit sensitivity study rather than a silent replacement.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from typing import Protocol

import numpy as np

from .constants import PHYSICAL_CONSTANTS
from .models import InitializationMode


class FieldLike(Protocol):
    def vector_t(self, xyz_mm: np.ndarray) -> np.ndarray: ...
    def magnitude_t(self, xyz_mm: np.ndarray) -> float: ...


class PotentialLike(Protocol):
    def value_v(self, xyz_mm: np.ndarray) -> float: ...


class TrajectoryStatus(StrEnum):
    TRAPPED = "trapped"
    ESCAPED_UPSTREAM = "escaped_upstream"
    ESCAPED_DOWNSTREAM = "escaped_downstream"
    INVALID = "invalid"


class TraceStatus(StrEnum):
    TURNING_POINT = "turning_point"
    OPEN_DOMAIN_EXIT = "open_domain_exit"
    INVALID = "invalid"
    MAX_STEPS = "max_steps"


@dataclass(frozen=True, slots=True)
class InitialInvariantState:
    guiding_center_mm: np.ndarray
    total_energy_ev: float
    magnetic_moment_ev_per_t: float
    parallel_velocity_m_s: float
    parallel_energy_ev: float
    field_t: float
    initialization_mode: InitializationMode


@dataclass(frozen=True, slots=True)
class TraceResult:
    status: TraceStatus
    steps: int
    minimum_parallel_energy_ev: float
    message: str

    @property
    def has_barrier(self) -> bool:
        return self.status is TraceStatus.TURNING_POINT


@dataclass(frozen=True, slots=True)
class TrajectoryResult:
    status: TrajectoryStatus
    upstream_barrier: bool
    downstream_barrier: bool
    steps_upstream: int
    steps_downstream: int
    minimum_parallel_energy_ev: float
    message: str = ""


def kinetic_energy_ev(velocity_m_s: np.ndarray) -> float:
    velocity = np.asarray(velocity_m_s, dtype=float)
    v2 = float(np.dot(velocity, velocity))
    return 0.5 * PHYSICAL_CONSTANTS.proton_mass_kg * v2 / PHYSICAL_CONSTANTS.proton_charge_c


def _transverse_energy_xy_ev(velocity_m_s: np.ndarray) -> float:
    velocity = np.asarray(velocity_m_s, dtype=float)
    return (
        0.5
        * PHYSICAL_CONSTANTS.proton_mass_kg
        * float(velocity[0] ** 2 + velocity[1] ** 2)
        / PHYSICAL_CONSTANTS.proton_charge_c
    )


def _initialize_thesis_legacy(
    position_mm: np.ndarray,
    velocity_m_s: np.ndarray,
    field: FieldLike,
    potential: PotentialLike,
) -> InitialInvariantState:
    """Initialize using the dissertation's Eqs. 5.22--5.25 convention."""
    position = np.asarray(position_mm, dtype=float)
    velocity = np.asarray(velocity_m_s, dtype=float)
    b_birth = float(field.magnitude_t(position))
    if not np.isfinite(b_birth) or b_birth <= 0:
        raise ValueError("invalid magnetic field at the proton birth point")

    v_perp_xy = float(np.hypot(velocity[0], velocity[1]))
    cyclotron_radius_m = (
        PHYSICAL_CONSTANTS.proton_mass_kg
        * v_perp_xy
        / (PHYSICAL_CONSTANTS.proton_charge_c * b_birth)
    )
    angle = float(np.arctan2(velocity[1], velocity[0]))
    guiding_center = position.copy()
    guiding_center[0] += 1e3 * cyclotron_radius_m * np.sin(angle)
    guiding_center[1] -= 1e3 * cyclotron_radius_m * np.cos(angle)
    # The printed model keeps the guiding-center axial coordinate equal to the
    # proton birth coordinate.
    guiding_center[2] = position[2]

    b_gc = float(field.magnitude_t(guiding_center))
    if not np.isfinite(b_gc) or b_gc <= 0:
        raise ValueError("invalid magnetic field at the initial guiding center")
    transverse_energy = _transverse_energy_xy_ev(velocity)
    magnetic_moment = transverse_energy / b_gc
    electrostatic = float(potential.value_v(guiding_center))
    total_energy = kinetic_energy_ev(velocity) + electrostatic
    parallel_energy = total_energy - electrostatic - magnetic_moment * b_gc
    return InitialInvariantState(
        guiding_center_mm=guiding_center,
        total_energy_ev=total_energy,
        magnetic_moment_ev_per_t=magnetic_moment,
        parallel_velocity_m_s=float(velocity[2]),
        parallel_energy_ev=max(float(parallel_energy), 0.0),
        field_t=b_gc,
        initialization_mode=InitializationMode.THESIS_LEGACY,
    )


def _initialize_local_field_vector(
    position_mm: np.ndarray,
    velocity_m_s: np.ndarray,
    field: FieldLike,
    potential: PotentialLike,
) -> InitialInvariantState:
    position = np.asarray(position_mm, dtype=float)
    velocity = np.asarray(velocity_m_s, dtype=float)
    b_vector = np.asarray(field.vector_t(position), dtype=float)
    b_magnitude = float(np.linalg.norm(b_vector))
    if not np.isfinite(b_magnitude) or b_magnitude <= 0:
        raise ValueError("invalid magnetic field at the proton birth point")
    b_hat = b_vector / b_magnitude
    v_parallel = float(np.dot(velocity, b_hat))
    v_perpendicular = velocity - v_parallel * b_hat
    transverse_energy = (
        0.5
        * PHYSICAL_CONSTANTS.proton_mass_kg
        * float(np.dot(v_perpendicular, v_perpendicular))
        / PHYSICAL_CONSTANTS.proton_charge_c
    )
    # Vector guiding-center displacement r_gc = r + m(v × B)/(qB²).
    offset_m = (
        PHYSICAL_CONSTANTS.proton_mass_kg
        * np.cross(velocity, b_vector)
        / (PHYSICAL_CONSTANTS.proton_charge_c * b_magnitude * b_magnitude)
    )
    guiding_center = position + 1e3 * offset_m
    b_gc = float(field.magnitude_t(guiding_center))
    magnetic_moment = transverse_energy / b_magnitude
    electrostatic = float(potential.value_v(guiding_center))
    total_energy = kinetic_energy_ev(velocity) + electrostatic
    parallel_energy = total_energy - electrostatic - magnetic_moment * b_gc
    return InitialInvariantState(
        guiding_center_mm=guiding_center,
        total_energy_ev=total_energy,
        magnetic_moment_ev_per_t=magnetic_moment,
        parallel_velocity_m_s=v_parallel,
        parallel_energy_ev=max(float(parallel_energy), 0.0),
        field_t=b_gc,
        initialization_mode=InitializationMode.LOCAL_FIELD_VECTOR,
    )


def initialize_invariants(
    position_mm: np.ndarray,
    velocity_m_s: np.ndarray,
    field: FieldLike,
    potential: PotentialLike,
    *,
    mode: InitializationMode = InitializationMode.THESIS_LEGACY,
) -> InitialInvariantState:
    """Construct the initial guiding center and adiabatic invariants."""
    mode = InitializationMode(mode)
    if mode is InitializationMode.THESIS_LEGACY:
        return _initialize_thesis_legacy(position_mm, velocity_m_s, field, potential)
    return _initialize_local_field_vector(position_mm, velocity_m_s, field, potential)


def _parallel_energy_ev(
    point_mm: np.ndarray,
    total_energy_ev: float,
    magnetic_moment_ev_per_t: float,
    field: FieldLike,
    potential: PotentialLike,
) -> float:
    return float(
        total_energy_ev
        - float(potential.value_v(point_mm))
        - magnetic_moment_ev_per_t * float(field.magnitude_t(point_mm))
    )


def _dxy_dz(point_mm: np.ndarray, field: FieldLike) -> np.ndarray:
    bx, by, bz = np.asarray(field.vector_t(point_mm), dtype=float)
    if not np.all(np.isfinite((bx, by, bz))):
        raise ValueError("non-finite magnetic-field interpolation")
    if abs(bz) < 1e-12:
        raise ValueError("Bz is too small for z-parameterized field-line tracing")
    return np.asarray([bx / bz, by / bz], dtype=float)


def _axial_step(z: float, dz: float, lo: float, hi: float) -> float:
    """Stop at the axial face. A transverse exit must still fail interpolation."""
    if not lo <= z <= hi:
        raise ValueError("Start outside the modeled axial interval")
    return min(hi - z, max(lo - z, dz))


def _rk4_field_line_step(point_mm: np.ndarray, dz_mm: float, field: FieldLike) -> np.ndarray:
    x, y, z = map(float, point_mm)

    def derivative(x_value: float, y_value: float, z_value: float) -> np.ndarray:
        return _dxy_dz(np.asarray([x_value, y_value, z_value]), field)

    k1 = derivative(x, y, z)
    k2 = derivative(x + 0.5 * dz_mm * k1[0], y + 0.5 * dz_mm * k1[1], z + 0.5 * dz_mm)
    k3 = derivative(x + 0.5 * dz_mm * k2[0], y + 0.5 * dz_mm * k2[1], z + 0.5 * dz_mm)
    k4 = derivative(x + dz_mm * k3[0], y + dz_mm * k3[1], z + dz_mm)
    xy = np.asarray([x, y]) + (dz_mm / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
    return np.asarray([xy[0], xy[1], z + dz_mm])


def _trace_to_barrier(
    start_mm: np.ndarray,
    direction: int,
    total_energy_ev: float,
    magnetic_moment_ev_per_t: float,
    field: FieldLike,
    potential: PotentialLike,
    *,
    z_min_mm: float,
    z_max_mm: float,
    step_mm: float,
    max_steps: int,
) -> TraceResult:
    if direction not in (-1, 1):
        raise ValueError("direction must be -1 or +1")
    point = np.asarray(start_mm, dtype=float).copy()
    dz = direction * abs(step_mm)
    try:
        minimum = _parallel_energy_ev(
            point, total_energy_ev, magnetic_moment_ev_per_t, field, potential
        )
    except (ValueError, IndexError) as exc:
        return TraceResult(TraceStatus.INVALID, 0, np.nan, f"initial interpolation failed: {exc}")

    for step in range(1, max_steps + 1):
        try:
            candidate = _rk4_field_line_step(
                point, _axial_step(point[2], dz, z_min_mm, z_max_mm), field
            )
        except (ValueError, IndexError) as exc:
            return TraceResult(
                TraceStatus.INVALID, step, minimum, f"field-line integration failed: {exc}"
            )
        if candidate[2] <= z_min_mm or candidate[2] >= z_max_mm:
            return TraceResult(
                TraceStatus.OPEN_DOMAIN_EXIT,
                step,
                minimum,
                "field line reached the modeled axial boundary without a turning point",
            )
        try:
            energy = _parallel_energy_ev(
                candidate, total_energy_ev, magnetic_moment_ev_per_t, field, potential
            )
        except (ValueError, IndexError) as exc:
            return TraceResult(
                TraceStatus.INVALID, step, minimum, f"potential/field interpolation failed: {exc}"
            )
        if not np.isfinite(energy):
            return TraceResult(TraceStatus.INVALID, step, minimum, "non-finite parallel energy")
        minimum = min(minimum, energy)
        if energy <= 0.0:
            return TraceResult(
                TraceStatus.TURNING_POINT,
                step,
                minimum,
                "adiabatic effective-potential turning point found",
            )
        point = candidate
    return TraceResult(
        TraceStatus.MAX_STEPS,
        max_steps,
        minimum,
        "maximum field-line steps reached before a boundary or turning point",
    )


def classify_effective_potential(
    position_mm: np.ndarray,
    velocity_m_s: np.ndarray,
    field: FieldLike,
    potential: PotentialLike,
    *,
    initialization_mode: InitializationMode = InitializationMode.THESIS_LEGACY,
    z_min_mm: float = 0.0,
    z_max_mm: float = 400.0,
    step_mm: float = 0.2,
    max_steps: int = 5_000,
) -> TrajectoryResult:
    """Classify trapping by locating effective-potential barriers on both sides."""
    try:
        state = initialize_invariants(
            position_mm, velocity_m_s, field, potential, mode=initialization_mode
        )
    except (ValueError, IndexError) as exc:
        return TrajectoryResult(
            TrajectoryStatus.INVALID, False, False, 0, 0, np.nan, f"initialization failed: {exc}"
        )

    downstream = _trace_to_barrier(
        state.guiding_center_mm,
        -1,
        state.total_energy_ev,
        state.magnetic_moment_ev_per_t,
        field,
        potential,
        z_min_mm=z_min_mm,
        z_max_mm=z_max_mm,
        step_mm=step_mm,
        max_steps=max_steps,
    )
    upstream = _trace_to_barrier(
        state.guiding_center_mm,
        +1,
        state.total_energy_ev,
        state.magnetic_moment_ev_per_t,
        field,
        potential,
        z_min_mm=z_min_mm,
        z_max_mm=z_max_mm,
        step_mm=step_mm,
        max_steps=max_steps,
    )
    minimum_values = [
        x
        for x in (downstream.minimum_parallel_energy_ev, upstream.minimum_parallel_energy_ev)
        if np.isfinite(x)
    ]
    minimum = min(minimum_values) if minimum_values else np.nan

    if downstream.status in {TraceStatus.INVALID, TraceStatus.MAX_STEPS} or upstream.status in {
        TraceStatus.INVALID,
        TraceStatus.MAX_STEPS,
    }:
        status = TrajectoryStatus.INVALID
    elif downstream.has_barrier and upstream.has_barrier:
        status = TrajectoryStatus.TRAPPED
    elif not upstream.has_barrier and downstream.has_barrier:
        status = TrajectoryStatus.ESCAPED_UPSTREAM
    elif upstream.has_barrier and not downstream.has_barrier:
        status = TrajectoryStatus.ESCAPED_DOWNSTREAM
    else:
        status = (
            TrajectoryStatus.ESCAPED_UPSTREAM
            if state.parallel_velocity_m_s >= 0
            else TrajectoryStatus.ESCAPED_DOWNSTREAM
        )
    return TrajectoryResult(
        status=status,
        upstream_barrier=upstream.has_barrier,
        downstream_barrier=downstream.has_barrier,
        steps_upstream=upstream.steps,
        steps_downstream=downstream.steps,
        minimum_parallel_energy_ev=minimum,
        message=(
            f"initialization={state.initialization_mode.value}; "
            f"upstream={upstream.status.value}: {upstream.message}; "
            f"downstream={downstream.status.value}: {downstream.message}"
        ),
    )


def classify_legacy_rk4(
    position_mm: np.ndarray,
    velocity_m_s: np.ndarray,
    field: FieldLike,
    potential: PotentialLike,
    *,
    initialization_mode: InitializationMode = InitializationMode.THESIS_LEGACY,
    z_min_mm: float = 0.0,
    z_max_mm: float = 400.0,
    time_step_multiplier: float = 5.0,
    max_steps: int = 200_000,
) -> TrajectoryResult:
    """Time-stepped RK4 implementation close to the dissertation description."""
    try:
        state = initialize_invariants(
            position_mm, velocity_m_s, field, potential, mode=initialization_mode
        )
    except (ValueError, IndexError) as exc:
        return TrajectoryResult(
            TrajectoryStatus.INVALID, False, False, 0, 0, np.nan, f"initialization failed: {exc}"
        )
    point = state.guiding_center_mm.copy()
    sign = 1.0 if state.parallel_velocity_m_s >= 0 else -1.0
    cyclotron_period = (
        2.0
        * np.pi
        * PHYSICAL_CONSTANTS.proton_mass_kg
        / (PHYSICAL_CONSTANTS.proton_charge_c * state.field_t)
    )
    if time_step_multiplier <= 0:
        raise ValueError("time_step_multiplier must be positive")
    dt = time_step_multiplier * cyclotron_period
    reflected_upstream = False
    reflected_downstream = False
    minimum = state.parallel_energy_ev

    for step in range(1, max_steps + 1):
        try:
            parallel_energy = _parallel_energy_ev(
                point,
                state.total_energy_ev,
                state.magnetic_moment_ev_per_t,
                field,
                potential,
            )
            minimum = min(minimum, parallel_energy)
            speed = np.sqrt(
                max(
                    0.0,
                    2.0
                    * parallel_energy
                    * PHYSICAL_CONSTANTS.proton_charge_c
                    / PHYSICAL_CONSTANTS.proton_mass_kg,
                )
            )
            vz = sign * speed
            dz_mm = vz * dt * 1e3
            candidate = _rk4_field_line_step(
                point, _axial_step(point[2], dz_mm, z_min_mm, z_max_mm), field
            )
            if candidate[2] <= z_min_mm:
                return TrajectoryResult(
                    TrajectoryStatus.ESCAPED_DOWNSTREAM,
                    reflected_upstream,
                    reflected_downstream,
                    step,
                    step,
                    minimum,
                )
            if candidate[2] >= z_max_mm:
                return TrajectoryResult(
                    TrajectoryStatus.ESCAPED_UPSTREAM,
                    reflected_upstream,
                    reflected_downstream,
                    step,
                    step,
                    minimum,
                )
            candidate_energy = _parallel_energy_ev(
                candidate,
                state.total_energy_ev,
                state.magnetic_moment_ev_per_t,
                field,
                potential,
            )
        except (ValueError, IndexError) as exc:
            return TrajectoryResult(
                TrajectoryStatus.INVALID,
                reflected_upstream,
                reflected_downstream,
                step,
                step,
                minimum,
                f"legacy integration failed: {exc}",
            )

        if candidate_energy <= 0.0:
            if sign > 0:
                reflected_upstream = True
            else:
                reflected_downstream = True
            if reflected_upstream and reflected_downstream:
                return TrajectoryResult(
                    TrajectoryStatus.TRAPPED,
                    True,
                    True,
                    step,
                    step,
                    minimum,
                    f"initialization={state.initialization_mode.value}",
                )
            sign *= -1.0
            continue
        point = candidate

    return TrajectoryResult(
        TrajectoryStatus.INVALID,
        reflected_upstream,
        reflected_downstream,
        max_steps,
        max_steps,
        minimum,
        "legacy integration reached max_steps",
    )
