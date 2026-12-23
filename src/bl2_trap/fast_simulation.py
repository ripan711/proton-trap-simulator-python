"""Vectorized effective-potential Monte Carlo for interactive and scan workloads.

The scalar trajectory module remains the transparent reference implementation.
This module processes events in batches and traces field lines with a vectorized
second-order midpoint step.  The numerical step is user-controlled and should be
convergence-tested for production results.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Protocol

import numpy as np

from .cases import get_case
from .constants import PHYSICAL_CONSTANTS
from .correction import fixed_vertex_fraction_uncertainty, source_fraction_uncertainty
from .models import (
    BeamMode,
    InitializationMode,
    SimulationResult,
    SimulationSettings,
    TrajectoryMode,
    TrapConfiguration,
)
from .simulation import (
    SimulationContext,
    configuration_for_case,
    configuration_metadata,
    sample_population,
)


class VectorFieldLike(Protocol):
    def vector_t(self, xyz_mm: np.ndarray) -> np.ndarray: ...
    def magnitude_t(self, xyz_mm: np.ndarray) -> np.ndarray: ...


class VectorPotentialLike(Protocol):
    def value_v(self, xyz_mm: np.ndarray) -> np.ndarray: ...


_BARRIER = np.int8(1)
_OPEN = np.int8(2)
_INVALID = np.int8(3)
_MAX_STEPS = np.int8(4)


@dataclass(frozen=True, slots=True)
class BatchInitialState:
    guiding_center_mm: np.ndarray
    total_energy_ev: np.ndarray
    magnetic_moment_ev_per_t: np.ndarray
    parallel_velocity_m_s: np.ndarray
    valid: np.ndarray


def _contains(obj: object, points: np.ndarray) -> np.ndarray:
    method = getattr(obj, "contains", None)
    if method is None:
        return np.ones(points.shape[0], dtype=bool)
    return np.asarray(method(points), dtype=bool)


def _field_vector(field: VectorFieldLike, points: np.ndarray) -> np.ndarray:
    values = np.asarray(field.vector_t(points), dtype=float)
    if values.shape != points.shape:
        raise ValueError("vectorized magnetic field returned an unexpected shape")
    return values


def _potential_values(potential: VectorPotentialLike, points: np.ndarray) -> np.ndarray:
    values = np.asarray(potential.value_v(points), dtype=float)
    if values.shape != (points.shape[0],):
        raise ValueError("vectorized electrostatic potential returned an unexpected shape")
    return values


def initialize_batch(
    positions_mm: np.ndarray,
    velocities_m_s: np.ndarray,
    field: VectorFieldLike,
    potential: VectorPotentialLike,
    mode: InitializationMode,
) -> BatchInitialState:
    positions = np.asarray(positions_mm, dtype=float)
    velocities = np.asarray(velocities_m_s, dtype=float)
    if positions.shape != velocities.shape or positions.ndim != 2 or positions.shape[1] != 3:
        raise ValueError("positions and velocities must both have shape (N,3)")
    n = positions.shape[0]
    guiding_center = np.full_like(positions, np.nan)
    total_energy = np.full(n, np.nan)
    mu = np.full(n, np.nan)
    v_parallel = np.full(n, np.nan)
    valid = _contains(field, positions)
    valid &= np.all(np.isfinite(positions), axis=1) & np.all(np.isfinite(velocities), axis=1)
    indices = np.flatnonzero(valid)
    if not indices.size:
        return BatchInitialState(guiding_center, total_energy, mu, v_parallel, valid)

    birth = positions[indices]
    velocity = velocities[indices]
    b_vector = _field_vector(field, birth)
    b_birth = np.linalg.norm(b_vector, axis=1)
    local_valid = np.isfinite(b_birth) & (b_birth > 0.0)
    failed = indices[~local_valid]
    valid[failed] = False
    indices = indices[local_valid]
    if not indices.size:
        return BatchInitialState(guiding_center, total_energy, mu, v_parallel, valid)
    birth = positions[indices]
    velocity = velocities[indices]
    b_vector = b_vector[local_valid]
    b_birth = b_birth[local_valid]

    if mode is InitializationMode.THESIS_LEGACY:
        v_perp = np.hypot(velocity[:, 0], velocity[:, 1])
        radius_m = (
            PHYSICAL_CONSTANTS.proton_mass_kg
            * v_perp
            / (PHYSICAL_CONSTANTS.proton_charge_c * b_birth)
        )
        angle = np.arctan2(velocity[:, 1], velocity[:, 0])
        gc = birth.copy()
        gc[:, 0] += 1e3 * radius_m * np.sin(angle)
        gc[:, 1] -= 1e3 * radius_m * np.cos(angle)
        gc[:, 2] = birth[:, 2]
        vpar = velocity[:, 2]
        transverse_energy = (
            0.5
            * PHYSICAL_CONSTANTS.proton_mass_kg
            * (velocity[:, 0] ** 2 + velocity[:, 1] ** 2)
            / PHYSICAL_CONSTANTS.proton_charge_c
        )
    else:
        b_hat = b_vector / b_birth[:, None]
        vpar = np.sum(velocity * b_hat, axis=1)
        v_perp_vector = velocity - vpar[:, None] * b_hat
        transverse_energy = (
            0.5
            * PHYSICAL_CONSTANTS.proton_mass_kg
            * np.sum(v_perp_vector**2, axis=1)
            / PHYSICAL_CONSTANTS.proton_charge_c
        )
        offset_m = (
            PHYSICAL_CONSTANTS.proton_mass_kg
            * np.cross(velocity, b_vector)
            / (PHYSICAL_CONSTANTS.proton_charge_c * b_birth[:, None] ** 2)
        )
        gc = birth + 1e3 * offset_m

    local_valid = _contains(field, gc) & _contains(potential, gc)
    valid[indices[~local_valid]] = False
    indices = indices[local_valid]
    gc = gc[local_valid]
    velocity = velocity[local_valid]
    b_birth = b_birth[local_valid]
    transverse_energy = transverse_energy[local_valid]
    vpar = vpar[local_valid]
    if not indices.size:
        return BatchInitialState(guiding_center, total_energy, mu, v_parallel, valid)

    b_gc = np.linalg.norm(_field_vector(field, gc), axis=1)
    phi_gc = _potential_values(potential, gc)
    kinetic = (
        0.5
        * PHYSICAL_CONSTANTS.proton_mass_kg
        * np.sum(velocity**2, axis=1)
        / PHYSICAL_CONSTANTS.proton_charge_c
    )
    if mode is InitializationMode.THESIS_LEGACY:
        mu_local = transverse_energy / b_gc
    else:
        mu_local = transverse_energy / b_birth
    local_valid = (
        np.isfinite(b_gc)
        & (b_gc > 0.0)
        & np.isfinite(phi_gc)
        & np.isfinite(mu_local)
        & (mu_local >= 0.0)
    )
    valid[indices[~local_valid]] = False
    indices = indices[local_valid]
    guiding_center[indices] = gc[local_valid]
    total_energy[indices] = kinetic[local_valid] + phi_gc[local_valid]
    mu[indices] = mu_local[local_valid]
    v_parallel[indices] = vpar[local_valid]
    return BatchInitialState(guiding_center, total_energy, mu, v_parallel, valid)


def _midpoint_field_step(
    points_mm: np.ndarray,
    dz_mm: np.ndarray,
    field: VectorFieldLike,
) -> tuple[np.ndarray, np.ndarray]:
    """Second-order field-line step; returns candidates and per-row validity."""
    b0 = _field_vector(field, points_mm)
    bz0 = b0[:, 2]
    valid = np.isfinite(bz0) & (np.abs(bz0) > 1e-12)
    midpoint = points_mm.copy()
    midpoint[:, 0] += 0.5 * dz_mm * np.divide(b0[:, 0], bz0, out=np.zeros_like(bz0), where=valid)
    midpoint[:, 1] += 0.5 * dz_mm * np.divide(b0[:, 1], bz0, out=np.zeros_like(bz0), where=valid)
    midpoint[:, 2] += 0.5 * dz_mm
    valid &= _contains(field, midpoint)
    candidate = points_mm.copy()
    good = np.flatnonzero(valid)
    if good.size:
        bmid = _field_vector(field, midpoint[good])
        bzmid = bmid[:, 2]
        finite = np.isfinite(bzmid) & (np.abs(bzmid) > 1e-12)
        valid[good[~finite]] = False
        good = good[finite]
        bmid = bmid[finite]
        bzmid = bzmid[finite]
        candidate[good, 0] += dz_mm[good] * bmid[:, 0] / bzmid
        candidate[good, 1] += dz_mm[good] * bmid[:, 1] / bzmid
        candidate[good, 2] += dz_mm[good]
    return candidate, valid


def trace_batch_to_side(
    state: BatchInitialState,
    field: VectorFieldLike,
    potential: VectorPotentialLike,
    *,
    direction: int,
    z_min_mm: float,
    z_max_mm: float,
    step_mm: float,
    max_steps: int,
) -> np.ndarray:
    if direction not in (-1, 1):
        raise ValueError("direction must be -1 or +1")
    n = state.valid.size
    trace = np.full(n, _INVALID, dtype=np.int8)
    active = state.valid.copy()
    trace[active] = 0
    points = state.guiding_center_mm.copy()
    boundary = z_max_mm if direction > 0 else z_min_mm

    for _ in range(max_steps):
        indices = np.flatnonzero(active)
        if not indices.size:
            break
        current = points[indices]
        distance = direction * (boundary - current[:, 2])
        already_at_boundary = distance <= 1e-12
        if np.any(already_at_boundary):
            opened = indices[already_at_boundary]
            trace[opened] = _OPEN
            active[opened] = False
        indices = indices[~already_at_boundary]
        if not indices.size:
            continue
        current = points[indices]
        distance = direction * (boundary - current[:, 2])
        dz = direction * np.minimum(abs(step_mm), distance)
        try:
            candidate, integration_valid = _midpoint_field_step(current, dz, field)
        except (ValueError, IndexError, FloatingPointError):
            trace[indices] = _INVALID
            active[indices] = False
            continue
        invalid_indices = indices[~integration_valid]
        trace[invalid_indices] = _INVALID
        active[invalid_indices] = False
        indices = indices[integration_valid]
        candidate = candidate[integration_valid]
        dz = dz[integration_valid]
        if not indices.size:
            continue
        domain_valid = _contains(field, candidate) & _contains(potential, candidate)
        invalid_indices = indices[~domain_valid]
        trace[invalid_indices] = _INVALID
        active[invalid_indices] = False
        indices = indices[domain_valid]
        candidate = candidate[domain_valid]
        dz = dz[domain_valid]
        if not indices.size:
            continue
        try:
            phi = _potential_values(potential, candidate)
            bmag = np.linalg.norm(_field_vector(field, candidate), axis=1)
            parallel_energy = (
                state.total_energy_ev[indices]
                - phi
                - state.magnetic_moment_ev_per_t[indices] * bmag
            )
        except (ValueError, IndexError, FloatingPointError):
            trace[indices] = _INVALID
            active[indices] = False
            continue
        finite = np.isfinite(parallel_energy)
        trace[indices[~finite]] = _INVALID
        active[indices[~finite]] = False
        indices = indices[finite]
        candidate = candidate[finite]
        dz = dz[finite]
        parallel_energy = parallel_energy[finite]
        if not indices.size:
            continue
        barrier = parallel_energy <= 0.0
        barrier_indices = indices[barrier]
        trace[barrier_indices] = _BARRIER
        active[barrier_indices] = False
        continuing = ~barrier
        indices = indices[continuing]
        candidate = candidate[continuing]
        dz = dz[continuing]
        if not indices.size:
            continue
        points[indices] = candidate
        reached = np.isclose(candidate[:, 2], boundary, atol=1e-10) | (
            np.abs(dz) + 1e-12 >= direction * (boundary - (candidate[:, 2] - dz))
        )
        opened = indices[reached]
        trace[opened] = _OPEN
        active[opened] = False

    trace[active] = _MAX_STEPS
    return trace


def _sample_vertices_and_velocities(
    configuration: TrapConfiguration,
    case_id: int,
    context: SimulationContext,
    settings: SimulationSettings,
    rng: np.random.Generator,
    n: int,
) -> tuple[np.ndarray, np.ndarray]:
    case = get_case(configuration.definition.kind, case_id)
    positions, velocities, _ = sample_population(case, context, settings, rng, n)
    return positions, velocities


def run_simulation_fast(
    configuration: TrapConfiguration,
    case_id: int,
    context: SimulationContext,
    settings: SimulationSettings | None = None,
    *,
    batch_size: int = 2_000,
    progress: Callable[[int, int], None] | None = None,
) -> SimulationResult:
    """Run a vectorized fixed-vertex simulation.

    This backend is intended for the dashboard and trap scans.  It supports the
    effective-potential trajectory mode only; use :func:`run_simulation` for the
    scalar legacy time-step implementation.
    """
    settings = settings or SimulationSettings()
    if settings.trajectory_mode is not TrajectoryMode.EFFECTIVE_POTENTIAL:
        raise ValueError("fast simulation supports effective_potential mode only")
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    case = get_case(configuration.definition.kind, case_id)
    if case.beam_mode is BeamMode.PROFILE and context.beam_profile is None:
        raise ValueError(f"case {case_id} requires a beam profile")
    configuration = configuration_for_case(configuration, case)

    rng = np.random.default_rng(settings.seed)
    trapped_total = 0
    upstream_total = 0
    downstream_total = 0
    invalid_total = 0
    processed = 0
    for offset in range(0, settings.n_vertices, batch_size):
        n = min(batch_size, settings.n_vertices - offset)
        positions, velocities = _sample_vertices_and_velocities(
            configuration, case_id, context, settings, rng, n
        )
        state = initialize_batch(
            positions,
            velocities,
            context.field,  # type: ignore[arg-type]
            context.potential,  # type: ignore[arg-type]
            settings.initialization_mode,
        )
        down = trace_batch_to_side(
            state,
            context.field,  # type: ignore[arg-type]
            context.potential,  # type: ignore[arg-type]
            direction=-1,
            z_min_mm=settings.z_min_mm,
            z_max_mm=settings.z_max_mm,
            step_mm=settings.field_line_step_mm,
            max_steps=settings.max_field_steps,
        )
        up = trace_batch_to_side(
            state,
            context.field,  # type: ignore[arg-type]
            context.potential,  # type: ignore[arg-type]
            direction=+1,
            z_min_mm=settings.z_min_mm,
            z_max_mm=settings.z_max_mm,
            step_mm=settings.field_line_step_mm,
            max_steps=settings.max_field_steps,
        )
        invalid = (
            (~state.valid)
            | np.isin(down, (_INVALID, _MAX_STEPS))
            | np.isin(up, (_INVALID, _MAX_STEPS))
        )
        trapped = (~invalid) & (down == _BARRIER) & (up == _BARRIER)
        escaped_upstream = (
            (~invalid)
            & (up == _OPEN)
            & ((down == _BARRIER) | ((down == _OPEN) & (state.parallel_velocity_m_s >= 0.0)))
        )
        escaped_downstream = (
            (~invalid)
            & (down == _OPEN)
            & ((up == _BARRIER) | ((up == _OPEN) & (state.parallel_velocity_m_s < 0.0)))
        )
        unresolved = (~invalid) & ~(trapped | escaped_upstream | escaped_downstream)
        invalid |= unresolved
        trapped_total += int(trapped.sum())
        upstream_total += int(escaped_upstream.sum())
        downstream_total += int(escaped_downstream.sum())
        invalid_total += int(invalid.sum())
        processed += n
        if progress is not None:
            progress(processed, settings.n_vertices)

    fraction = trapped_total / settings.n_vertices if settings.n_vertices else np.nan
    uncertainty = (
        float(
            fixed_vertex_fraction_uncertainty(
                np.array(trapped_total), np.array(settings.n_vertices)
            )
        )
        if settings.n_vertices
        else np.nan
    )
    historical_uncertainty = (
        float(source_fraction_uncertainty(np.array(trapped_total), np.array(settings.n_vertices)))
        if settings.n_vertices
        else np.nan
    )
    return SimulationResult(
        trap_kind=configuration.definition.kind,
        central_electrodes=configuration.central_electrodes,
        case_id=case_id,
        seed=settings.seed,
        vertices=settings.n_vertices,
        trapped=trapped_total,
        escaped_upstream=upstream_total,
        escaped_downstream=downstream_total,
        invalid=invalid_total,
        trapped_fraction=float(fraction),
        statistical_uncertainty=float(uncertainty),
        metadata={
            **configuration_metadata(configuration),
            "trajectory_mode": settings.trajectory_mode.value,
            "initialization_mode": settings.initialization_mode.value,
            "event_sampling_mode": settings.event_sampling_mode.value,
            "simulation_backend": "vectorized_midpoint",
            "field_line_step_mm": settings.field_line_step_mm,
            "batch_size": batch_size,
            "case_description": case.description,
            "beam_probability_convention": (
                context.beam_profile.probability_convention
                if context.beam_profile is not None
                else "line"
            ),
            "stopping_rule": "fixed_vertices",
            "uncertainty_method": "binomial_fixed_vertices_delta",
            "historical_source_count_uncertainty": historical_uncertainty,
        },
    )
