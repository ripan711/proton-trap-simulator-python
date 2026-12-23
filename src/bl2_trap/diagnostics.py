"""Detailed Monte Carlo diagnostics for interactive inspection.

The high-statistics production APIs return compact summary counts.  This module
adds per-event records for dashboard plots, audit tables, and trajectory selection
without changing the validated summary calculations.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .cases import get_case
from .correction import fixed_vertex_fraction_uncertainty, source_fraction_uncertainty
from .fast_simulation import (
    _BARRIER,
    _INVALID,
    _MAX_STEPS,
    _OPEN,
    initialize_batch,
    trace_batch_to_side,
)
from .geometry import well_geometry
from .historical_legacy import source_exact_trajectory, source_guiding_center_mm
from .models import (
    MonteCarloCase,
    SimulationResult,
    SimulationSettings,
    TrajectoryMode,
    TrapConfiguration,
)
from .simulation import (
    SimulationContext,
    configuration_for_case,
    configuration_metadata,
    sample_population_in_field_domain,
)
from .source_rk4_batch import SourceRK4BatchResult, run_source_rk4_batch
from .trajectory import (
    TrajectoryStatus,
    classify_legacy_rk4,
    initialize_invariants,
)


@dataclass(slots=True)
class DetailedSimulationResult:
    """Summary plus one row per simulated decay vertex."""

    summary: SimulationResult
    events: pd.DataFrame
    event_archive_path: str | None = None
    event_archive_rows: int = 0


def _resolved_case(
    configuration: TrapConfiguration,
    case_id: int,
    case_override: MonteCarloCase | None,
) -> MonteCarloCase:
    return case_override or get_case(configuration.definition.kind, case_id)


def _sample_population(
    configuration: TrapConfiguration,
    case: MonteCarloCase,
    context: SimulationContext,
    settings: SimulationSettings,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    return sample_population_in_field_domain(case, context, settings, rng, settings.n_vertices)


def _status_from_batch(
    down: np.ndarray, up: np.ndarray, state_valid: np.ndarray, v_parallel: np.ndarray
) -> np.ndarray:
    invalid = (
        (~state_valid) | np.isin(down, (_INVALID, _MAX_STEPS)) | np.isin(up, (_INVALID, _MAX_STEPS))
    )
    trapped = (~invalid) & (down == _BARRIER) & (up == _BARRIER)
    escaped_upstream = (
        (~invalid) & (up == _OPEN) & ((down == _BARRIER) | ((down == _OPEN) & (v_parallel >= 0.0)))
    )
    escaped_downstream = (
        (~invalid) & (down == _OPEN) & ((up == _BARRIER) | ((up == _OPEN) & (v_parallel < 0.0)))
    )
    unresolved = (~invalid) & ~(trapped | escaped_upstream | escaped_downstream)
    invalid |= unresolved
    status = np.full(state_valid.size, TrajectoryStatus.INVALID.value, dtype=object)
    status[trapped] = TrajectoryStatus.TRAPPED.value
    status[escaped_upstream] = TrajectoryStatus.ESCAPED_UPSTREAM.value
    status[escaped_downstream] = TrajectoryStatus.ESCAPED_DOWNSTREAM.value
    return status


def event_frame_from_arrays(
    positions: np.ndarray,
    velocities: np.ndarray,
    energies: np.ndarray,
    guiding_centers: np.ndarray,
    status: np.ndarray,
    upstream_barrier: np.ndarray,
    downstream_barrier: np.ndarray,
    minimum_parallel: np.ndarray,
    steps: np.ndarray,
    messages: np.ndarray,
    *,
    proton_id_start: int = 1,
) -> pd.DataFrame:
    """Build the common event-record table used by plots and exports."""
    n = positions.shape[0]
    radius = np.hypot(positions[:, 0], positions[:, 1])
    gc_radius = np.hypot(guiding_centers[:, 0], guiding_centers[:, 1])
    speed = np.linalg.norm(velocities, axis=1)
    return pd.DataFrame(
        {
            "proton_id": np.arange(proton_id_start, proton_id_start + n, dtype=int),
            "x_birth_mm": positions[:, 0],
            "y_birth_mm": positions[:, 1],
            "z_birth_mm": positions[:, 2],
            "r_birth_mm": radius,
            "kinetic_energy_ev": energies,
            "speed_m_s": speed,
            "vx_m_s": velocities[:, 0],
            "vy_m_s": velocities[:, 1],
            "vz_m_s": velocities[:, 2],
            "x_gc0_mm": guiding_centers[:, 0],
            "y_gc0_mm": guiding_centers[:, 1],
            "z_gc0_mm": guiding_centers[:, 2],
            "r_gc0_mm": gc_radius,
            "status": status,
            "upstream_barrier": upstream_barrier,
            "downstream_barrier": downstream_barrier,
            "minimum_parallel_energy_ev": minimum_parallel,
            "steps": steps,
            "message": messages,
        }
    )


def _add_transport_columns(frame: pd.DataFrame, batch: SourceRK4BatchResult) -> None:
    n = len(frame)
    for axis, coord in enumerate("xyz"):
        frame[f"{coord}_gc_last_mm"] = batch.last_position_mm[:n, axis]
    frame["max_abs_xy_mm"] = batch.max_abs_xy_mm[:n]
    frame["field_exit_stage"] = batch.field_exit_stage[:n]


def event_frame_from_source_batch(
    positions: np.ndarray,
    velocities: np.ndarray,
    energies: np.ndarray,
    batch: SourceRK4BatchResult,
    *,
    proton_id_start: int = 1,
) -> pd.DataFrame:
    """Convert retained events from a fixed-target RK4 run to diagnostics."""
    n = positions.shape[0]
    frame = event_frame_from_arrays(
        positions,
        velocities,
        energies,
        batch.guiding_center_mm[:n],
        batch.status[:n],
        batch.reflected_upstream[:n],
        batch.reflected_downstream[:n],
        batch.minimum_parallel_energy_ev[:n],
        batch.steps[:n],
        batch.messages[:n],
        proton_id_start=proton_id_start,
    )
    _add_transport_columns(frame, batch)
    frame["spatial_completion"] = batch.spatially_completed[:n]
    return frame


def run_detailed_simulation(
    configuration: TrapConfiguration,
    case_id: int,
    context: SimulationContext,
    settings: SimulationSettings | None = None,
    *,
    case_override: MonteCarloCase | None = None,
    progress: Callable[[int, int], None] | None = None,
) -> DetailedSimulationResult:
    """Run an interactive simulation and retain event-level diagnostics.

    The production Chapter 5 path uses the same batched RK4 kernel as fixed-target
    runs. The historical source-compatibility mode remains a separate scalar audit.
    """
    settings = settings or SimulationSettings()
    case = _resolved_case(configuration, case_id, case_override)
    configuration = configuration_for_case(configuration, case)
    rng = np.random.default_rng(settings.seed)
    positions, velocities, energies, domain_rejections = _sample_population(
        configuration, case, context, settings, rng
    )
    n = settings.n_vertices

    guiding_centers = np.full_like(positions, np.nan)
    minimum_parallel = np.full(n, np.nan)
    upstream_barrier = np.zeros(n, dtype=bool)
    downstream_barrier = np.zeros(n, dtype=bool)
    steps = np.zeros(n, dtype=int)
    messages = np.full(n, "", dtype=object)
    spatial_completion_count = 0

    if settings.trajectory_mode is TrajectoryMode.EFFECTIVE_POTENTIAL:
        state = initialize_batch(
            positions,
            velocities,
            context.field,  # type: ignore[arg-type]
            context.potential,  # type: ignore[arg-type]
            settings.initialization_mode,
        )
        guiding_centers = state.guiding_center_mm.copy()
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
        status = _status_from_batch(down, up, state.valid, state.parallel_velocity_m_s)
        downstream_barrier = down == _BARRIER
        upstream_barrier = up == _BARRIER
        messages[:] = "vectorized effective-potential classification"
        if progress is not None:
            progress(n, n)
    elif settings.trajectory_mode is TrajectoryMode.CHAPTER5_RK4:
        batch = run_source_rk4_batch(
            positions,
            velocities,
            context.field,
            context.potential,
            well_geometry(configuration),
            z_min_mm=settings.z_min_mm,
            z_max_mm=settings.z_max_mm,
            time_step_multiplier=settings.time_step_cyclotron_multiplier,
            max_steps=settings.max_field_steps,
            allow_spatial_completion=settings.allow_spatial_completion,
        )
        status = batch.status
        guiding_centers = batch.guiding_center_mm
        minimum_parallel = batch.minimum_parallel_energy_ev
        upstream_barrier = batch.reflected_upstream
        downstream_barrier = batch.reflected_downstream
        steps = batch.steps
        messages = batch.messages
        spatial_completion_count = int(np.count_nonzero(batch.spatially_completed))
        if progress is not None:
            progress(n, n)
    elif settings.trajectory_mode is TrajectoryMode.HISTORICAL_SOURCE_RK4:
        status = np.full(n, TrajectoryStatus.INVALID.value, dtype=object)
        for index, (position, velocity) in enumerate(zip(positions, velocities, strict=True)):
            try:
                birth_field = float(context.field.magnitude_t(position))
                guiding_centers[index] = source_guiding_center_mm(position, velocity, birth_field)
                result = source_exact_trajectory(
                    position,
                    velocity,
                    context.field,
                    context.potential,
                    well_geometry(configuration),
                    z_min_mm=settings.z_min_mm,
                    z_max_mm=settings.z_max_mm,
                    time_step_multiplier=settings.time_step_cyclotron_multiplier,
                    max_steps=settings.max_field_steps,
                )
                status[index] = result.status.value
                minimum_parallel[index] = result.minimum_parallel_energy_ev
                upstream_barrier[index] = result.upstream_barrier
                downstream_barrier[index] = result.downstream_barrier
                steps[index] = max(result.steps_upstream, result.steps_downstream)
                messages[index] = result.message
            except (ValueError, IndexError, FloatingPointError) as exc:
                messages[index] = f"historical source diagnostic failed: {exc}"
            if progress is not None and ((index + 1) == n or (index + 1) % max(1, n // 100) == 0):
                progress(index + 1, n)
    else:
        status = np.full(n, TrajectoryStatus.INVALID.value, dtype=object)
        for index, (position, velocity) in enumerate(zip(positions, velocities, strict=True)):
            try:
                init = initialize_invariants(
                    position,
                    velocity,
                    context.field,
                    context.potential,
                    mode=settings.initialization_mode,
                )
                guiding_centers[index] = init.guiding_center_mm
                result = classify_legacy_rk4(
                    position,
                    velocity,
                    context.field,
                    context.potential,
                    initialization_mode=settings.initialization_mode,
                    z_min_mm=settings.z_min_mm,
                    z_max_mm=settings.z_max_mm,
                    time_step_multiplier=settings.time_step_cyclotron_multiplier,
                    max_steps=settings.max_field_steps,
                )
                status[index] = result.status.value
                minimum_parallel[index] = result.minimum_parallel_energy_ev
                upstream_barrier[index] = result.upstream_barrier
                downstream_barrier[index] = result.downstream_barrier
                steps[index] = max(result.steps_upstream, result.steps_downstream)
                messages[index] = result.message
            except (ValueError, IndexError, FloatingPointError) as exc:
                messages[index] = f"event diagnostic failed: {exc}"
            if progress is not None and ((index + 1) == n or (index + 1) % max(1, n // 100) == 0):
                progress(index + 1, n)

    frame = event_frame_from_arrays(
        positions,
        velocities,
        energies,
        guiding_centers,
        status,
        upstream_barrier,
        downstream_barrier,
        minimum_parallel,
        steps,
        messages,
    )
    frame["spatial_completion"] = False
    if settings.trajectory_mode is TrajectoryMode.CHAPTER5_RK4:
        _add_transport_columns(frame, batch)
        frame["spatial_completion"] = batch.spatially_completed
    trapped = int(np.count_nonzero(status == TrajectoryStatus.TRAPPED.value))
    upstream = int(np.count_nonzero(status == TrajectoryStatus.ESCAPED_UPSTREAM.value))
    downstream = int(np.count_nonzero(status == TrajectoryStatus.ESCAPED_DOWNSTREAM.value))
    invalid = int(np.count_nonzero(status == TrajectoryStatus.INVALID.value))
    fraction = trapped / n if n else np.nan
    uncertainty = (
        float(fixed_vertex_fraction_uncertainty(np.array(trapped), np.array(n))) if n else np.nan
    )
    historical_uncertainty = (
        float(source_fraction_uncertainty(np.array(trapped), np.array(n))) if n else np.nan
    )
    summary = SimulationResult(
        trap_kind=configuration.definition.kind,
        central_electrodes=configuration.central_electrodes,
        case_id=case_id,
        seed=settings.seed,
        vertices=n,
        trapped=trapped,
        escaped_upstream=upstream,
        escaped_downstream=downstream,
        invalid=invalid,
        trapped_fraction=float(fraction),
        statistical_uncertainty=float(uncertainty),
        metadata={
            **configuration_metadata(configuration),
            "trajectory_mode": settings.trajectory_mode.value,
            "initialization_mode": settings.initialization_mode.value,
            "event_sampling_mode": settings.event_sampling_mode.value,
            "source_domain_mode": settings.source_domain_mode.value,
            "case_description": case.description,
            "detailed_event_records": True,
            "source_compatibility": (
                settings.trajectory_mode is TrajectoryMode.HISTORICAL_SOURCE_RK4
            ),
            "beam_probability_convention": (
                context.beam_profile.probability_convention
                if context.beam_profile is not None
                else "line"
            ),
            "field_domain_rejected_proposals": domain_rejections,
            "spatial_completion_enabled": settings.allow_spatial_completion,
            "spatial_completion_count": spatial_completion_count,
            "stopping_rule": "fixed_vertices",
            "uncertainty_method": "binomial_fixed_vertices_delta",
            "historical_source_count_uncertainty": historical_uncertainty,
        },
    )
    return DetailedSimulationResult(summary=summary, events=frame)
