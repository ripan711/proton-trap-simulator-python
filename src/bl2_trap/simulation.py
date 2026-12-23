"""Monte Carlo orchestration for BL2 trap-nonlinearity cases."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace

import numpy as np

from .beam import sample_radius, sample_radius_rejection, scale_radius_for_divergence
from .cases import get_case
from .correction import (
    fixed_trapped_fraction_uncertainty,
    fixed_vertex_fraction_uncertainty,
    source_fraction_uncertainty,
)
from .geometry import WellGeometry, electrode_groups, well_geometry
from .historical_legacy import (
    source_exact_radius_scale,
    source_exact_trajectory,
    source_guiding_center_mm,
)
from .models import (
    BeamMode,
    BeamProfile,
    DimensionSource,
    EventSamplingMode,
    LengthMode,
    MonteCarloCase,
    SimulationResult,
    SimulationSettings,
    SourceDomainMode,
    TrajectoryMode,
    TrapConfiguration,
)
from .recoil import (
    RecoilSpectrum,
    build_dissertation_recoil_spectrum,
    build_historical_source_recoil_spectrum,
    build_recoil_spectrum,
    sample_isotropic_velocity,
    sample_isotropic_velocity_relativistic,
    sample_recoil_energy,
    sample_recoil_energy_rejection,
)
from .source_rk4_batch import (
    SourceRK4BatchResult,
    run_source_rk4_batch,
    source_guiding_centers,
)
from .trajectory import (
    FieldLike,
    PotentialLike,
    TrajectoryStatus,
    classify_effective_potential,
    classify_legacy_rk4,
)

SourceBatchObserver = Callable[[np.ndarray, np.ndarray, np.ndarray, SourceRK4BatchResult], None]


@dataclass(frozen=True, slots=True)
class SimulationContext:
    field: FieldLike
    potential: PotentialLike
    beam_profile: BeamProfile | None = None
    recoil_spectrum: RecoilSpectrum | None = None


def configuration_metadata(configuration: TrapConfiguration) -> dict[str, object]:
    """Return the exact geometry identity stored with every simulation result."""
    groups = electrode_groups(configuration)
    well = well_geometry(configuration)
    return {
        "trap_label": configuration.definition.kind.label,
        "trap_configuration": (
            f"{configuration.definition.door_electrodes}-"
            f"{configuration.central_electrodes}-"
            f"{configuration.definition.door_electrodes}"
        ),
        "door_start_electrode": configuration.door_start_electrode,
        "door_electrode_ids": list(groups.door),
        "central_electrode_ids": list(groups.central),
        "mirror_electrode_ids": list(groups.mirror),
        "electrode_group_label": groups.label,
        "mirror_low_mm": well.mirror_low_mm,
        "mirror_high_mm": well.mirror_high_mm,
        "central_low_mm": well.central_low_mm,
        "central_high_mm": well.central_high_mm,
        "door_low_mm": well.door_low_mm,
        "door_high_mm": well.door_high_mm,
        "dimension_source": configuration.dimension_source.value,
    }


def validate_case_configuration(
    configuration: TrapConfiguration,
    case: MonteCarloCase,
) -> None:
    """Reject incomplete measured geometry before any events are generated."""
    if case.length_mode is not LengthMode.MEASURED:
        return
    if (
        configuration.dimension_source is DimensionSource.NOMINAL
        or configuration.electrode_lengths_mm is None
        or configuration.separations_mm is None
    ):
        raise ValueError(
            f"case {case.case_id} requires complete published or user-supplied electrode and spacer dimensions"
        )


def configuration_for_case(
    configuration: TrapConfiguration,
    case: MonteCarloCase,
) -> TrapConfiguration:
    """Return geometry that obeys the case recipe's uniform/measured length mode."""
    validate_case_configuration(configuration, case)
    if case.length_mode is LengthMode.UNIFORM and (
        configuration.electrode_lengths_mm is not None or configuration.separations_mm is not None
    ):
        return replace(
            configuration,
            electrode_lengths_mm=None,
            separations_mm=None,
            dimension_source=DimensionSource.NOMINAL,
        )
    return configuration


def sample_population(
    case: MonteCarloCase,
    context: SimulationContext,
    settings: SimulationSettings,
    rng: np.random.Generator,
    n: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sample birth positions, velocities, and recoil energies consistently.

    All scalar, detailed, and vectorized backends call this function so the
    selected event-generation convention cannot be silently ignored by one
    execution path.
    """
    z = rng.uniform(settings.z_min_mm, settings.z_max_mm, n)
    if case.beam_mode is BeamMode.LINE:
        radius = np.zeros(n)
    else:
        if context.beam_profile is None:
            raise ValueError(f"case {case.case_id} requires a beam profile")
        radius = (
            sample_radius_rejection(context.beam_profile, n, rng)
            if settings.event_sampling_mode
            in {EventSamplingMode.THESIS_VALIDATED, EventSamplingMode.HISTORICAL_SOURCE}
            else sample_radius(context.beam_profile, n, rng)
        )
        if case.divergent_beam:
            if (
                settings.trajectory_mode is TrajectoryMode.HISTORICAL_SOURCE_RK4
                and settings.strict_source_quirks
            ):
                radius = np.asarray(source_exact_radius_scale(radius, z * 1e-3), dtype=float)
            else:
                radius = scale_radius_for_divergence(
                    radius,
                    z,
                    upstream_radius_mm=settings.upstream_radius_mm,
                    divergence_angle_rad=settings.divergence_angle_rad,
                    upstream_z_mm=settings.reference_z_upstream_mm,
                )
    azimuth = rng.uniform(0.0, 2.0 * np.pi, n)
    positions = np.column_stack((radius * np.cos(azimuth), radius * np.sin(azimuth), z))
    if context.recoil_spectrum is not None:
        spectrum = context.recoil_spectrum
    elif settings.event_sampling_mode is EventSamplingMode.HISTORICAL_SOURCE:
        spectrum = build_historical_source_recoil_spectrum()
    elif settings.event_sampling_mode is EventSamplingMode.THESIS_VALIDATED:
        spectrum = build_dissertation_recoil_spectrum()
    else:
        spectrum = build_recoil_spectrum()
    energies = (
        sample_recoil_energy_rejection(n, rng, spectrum)
        if settings.event_sampling_mode
        in {EventSamplingMode.THESIS_VALIDATED, EventSamplingMode.HISTORICAL_SOURCE}
        else sample_recoil_energy(n, rng, spectrum)
    )
    # Chapter 5 explicitly adopts nonrelativistic mechanics after checking that
    # recoil-proton speeds are far below c.  Keep the historical procedure's
    # relativistic birth-speed conversion only in the named forensic sampler;
    # mixing it with the classical magnetic moment and energy invariant would
    # make the sampled T differ from 1/2 m v^2.
    velocities = (
        sample_isotropic_velocity_relativistic(energies, rng)
        if settings.event_sampling_mode is EventSamplingMode.HISTORICAL_SOURCE
        else sample_isotropic_velocity(energies, rng)
    )
    return positions, velocities, energies


def sample_population_in_field_domain(
    case: MonteCarloCase,
    context: SimulationContext,
    settings: SimulationSettings,
    rng: np.random.Generator,
    n: int,
    *,
    maximum_rejected_fraction: float = 0.05,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Sample ``n`` events and enforce the declared finite-domain policy.

    Strict mode is the scientific default: it draws the requested population once
    and stops if any birth point or initialized guiding center lacks validated
    field/potential coverage. Conditional mode is an explicitly labeled sensitivity
    option that replaces unsupported proposals; its rejection count is returned for
    audit metadata and a rejection fraction above five percent is an input error.
    Neither mode extrapolates or clips field values.
    """
    if n < 0:
        raise ValueError("n must be non-negative")
    if not 0.0 <= maximum_rejected_fraction < 1.0:
        raise ValueError("maximum_rejected_fraction must lie in [0, 1)")
    if n == 0:
        empty3 = np.empty((0, 3), dtype=float)
        return empty3, empty3.copy(), np.empty(0, dtype=float), 0

    if settings.source_domain_mode is SourceDomainMode.STRICT:
        positions, velocities, energies = sample_population(case, context, settings, rng, n)
        domain_method = getattr(context.field, "transport_contains", context.field.contains)
        inside = np.asarray(domain_method(positions), dtype=bool)
        unsupported_births = int(np.sum(~inside))
        if settings.trajectory_mode in {
            TrajectoryMode.CHAPTER5_RK4,
            TrajectoryMode.HISTORICAL_SOURCE_RK4,
        } and np.any(inside):
            inside_indices = np.flatnonzero(inside)
            birth_field = np.asarray(
                context.field.magnitude_t(positions[inside_indices]), dtype=float
            )
            finite_field = np.isfinite(birth_field) & (birth_field > 0.0)
            candidate_indices = inside_indices[finite_field]
            if settings.trajectory_mode is TrajectoryMode.CHAPTER5_RK4:
                guiding_centers = source_guiding_centers(
                    positions[candidate_indices],
                    velocities[candidate_indices],
                    birth_field[finite_field],
                )
            else:
                guiding_centers = np.vstack(
                    [
                        source_guiding_center_mm(position, velocity, b_value)
                        for position, velocity, b_value in zip(
                            positions[candidate_indices],
                            velocities[candidate_indices],
                            birth_field[finite_field],
                            strict=True,
                        )
                    ]
                )
            centers_inside = np.asarray(domain_method(guiding_centers), dtype=bool)
            potential_method = getattr(context.potential, "contains", None)
            if potential_method is not None:
                centers_inside &= np.asarray(potential_method(guiding_centers), dtype=bool)
            strict_inside = np.zeros(n, dtype=bool)
            strict_inside[candidate_indices[centers_inside]] = True
            inside = strict_inside
        if inside.shape != (n,):
            raise ValueError("magnetic-field domain check returned an unexpected shape")
        rejected = int(np.count_nonzero(~inside))
        if rejected:
            raise ValueError(
                "The declared beam/source distribution is not fully covered by the supplied "
                f"transport domain. Of {n} draws, {unsupported_births} births and "
                f"{rejected - unsupported_births} additional initializations failed the start checks "
                "(including the one-cell margin). Strict scientific mode never conditions "
                "the source by resampling. Check field coverage for the actual grid limits."
            )
        return positions, velocities, energies, 0

    positions_parts: list[np.ndarray] = []
    velocities_parts: list[np.ndarray] = []
    energies_parts: list[np.ndarray] = []
    accepted = 0
    rejected = 0
    proposals = 0
    attempts = 0
    while accepted < n:
        attempts += 1
        if attempts > 100:
            raise RuntimeError("field-domain source sampler did not converge")
        draw = n - accepted
        positions, velocities, energies = sample_population(case, context, settings, rng, draw)
        domain_method = getattr(context.field, "transport_contains", context.field.contains)
        inside = np.asarray(domain_method(positions), dtype=bool)
        if settings.trajectory_mode in {
            TrajectoryMode.CHAPTER5_RK4,
            TrajectoryMode.HISTORICAL_SOURCE_RK4,
        } and np.any(inside):
            inside_indices = np.flatnonzero(inside)
            birth_field = np.asarray(
                context.field.magnitude_t(positions[inside_indices]), dtype=float
            )
            finite_field = np.isfinite(birth_field) & (birth_field > 0.0)
            candidate_indices = inside_indices[finite_field]
            if settings.trajectory_mode is TrajectoryMode.CHAPTER5_RK4:
                guiding_centers = source_guiding_centers(
                    positions[candidate_indices],
                    velocities[candidate_indices],
                    birth_field[finite_field],
                )
            else:
                guiding_centers = np.vstack(
                    [
                        source_guiding_center_mm(position, velocity, b_value)
                        for position, velocity, b_value in zip(
                            positions[candidate_indices],
                            velocities[candidate_indices],
                            birth_field[finite_field],
                            strict=True,
                        )
                    ]
                )
            centers_inside = np.asarray(domain_method(guiding_centers), dtype=bool)
            potential_method = getattr(context.potential, "contains", None)
            if potential_method is not None:
                centers_inside &= np.asarray(potential_method(guiding_centers), dtype=bool)
            source_inside = np.zeros(draw, dtype=bool)
            source_inside[candidate_indices[centers_inside]] = True
            inside = source_inside
        if inside.shape != (draw,):
            raise ValueError("magnetic-field domain check returned an unexpected shape")
        proposals += draw
        rejected += int(np.count_nonzero(~inside))
        if np.any(inside):
            positions_parts.append(positions[inside])
            velocities_parts.append(velocities[inside])
            energies_parts.append(energies[inside])
            accepted += int(np.count_nonzero(inside))

    rejected_fraction = rejected / proposals
    if rejected_fraction > maximum_rejected_fraction:
        raise ValueError(
            "The beam source is not covered by the calculated magnetic-field map: "
            f"{rejected}/{proposals} proposals ({100.0 * rejected_fraction:.3f}%) lie "
            "outside its transverse domain. Supply a wider matching field map or correct "
            "the beam calibration/background model."
        )
    return (
        np.concatenate(positions_parts, axis=0)[:n],
        np.concatenate(velocities_parts, axis=0)[:n],
        np.concatenate(energies_parts, axis=0)[:n],
        rejected,
    )


def _slice_source_batch(batch: SourceRK4BatchResult, stop: int) -> SourceRK4BatchResult:
    """Return a leading event slice without importing pandas into the engine."""
    return SourceRK4BatchResult(
        status=batch.status[:stop].copy(),
        guiding_center_mm=batch.guiding_center_mm[:stop].copy(),
        minimum_parallel_energy_ev=batch.minimum_parallel_energy_ev[:stop].copy(),
        reflected_upstream=batch.reflected_upstream[:stop].copy(),
        reflected_downstream=batch.reflected_downstream[:stop].copy(),
        steps=batch.steps[:stop].copy(),
        messages=batch.messages[:stop].copy(),
        spatially_completed=batch.spatially_completed[:stop].copy(),
        last_position_mm=batch.last_position_mm[:stop].copy(),
        max_abs_xy_mm=batch.max_abs_xy_mm[:stop].copy(),
        field_exit_stage=batch.field_exit_stage[:stop].copy(),
    )


def run_simulation(
    configuration: TrapConfiguration,
    case_id: int,
    context: SimulationContext,
    settings: SimulationSettings | None = None,
    *,
    progress: Callable[[int, int], None] | None = None,
) -> SimulationResult:
    settings = settings or SimulationSettings()
    case = get_case(configuration.definition.kind, case_id)
    if case.beam_mode is BeamMode.PROFILE and context.beam_profile is None:
        raise ValueError(f"case {case_id} requires a beam profile")
    configuration = configuration_for_case(configuration, case)

    rng = np.random.default_rng(settings.seed)
    positions, velocities, _, domain_rejections = sample_population_in_field_domain(
        case,
        context,
        settings,
        rng,
        settings.n_vertices,
    )

    counts = {status: 0 for status in TrajectoryStatus}
    well = well_geometry(configuration)
    if settings.trajectory_mode is TrajectoryMode.CHAPTER5_RK4:
        batch = run_source_rk4_batch(
            positions,
            velocities,
            context.field,
            context.potential,
            well,
            z_min_mm=settings.z_min_mm,
            z_max_mm=settings.z_max_mm,
            time_step_multiplier=settings.time_step_cyclotron_multiplier,
            max_steps=settings.max_field_steps,
            allow_spatial_completion=settings.allow_spatial_completion,
        )
        for status in TrajectoryStatus:
            counts[status] = int(np.count_nonzero(batch.status == status.value))
        spatial_completion_count = int(np.count_nonzero(batch.spatially_completed))
        if progress is not None:
            progress(settings.n_vertices, settings.n_vertices)
    else:
        spatial_completion_count = 0
        for index, (position, velocity) in enumerate(
            zip(positions, velocities, strict=True), start=1
        ):
            if settings.trajectory_mode is TrajectoryMode.EFFECTIVE_POTENTIAL:
                result = classify_effective_potential(
                    position,
                    velocity,
                    context.field,
                    context.potential,
                    initialization_mode=settings.initialization_mode,
                    z_min_mm=settings.z_min_mm,
                    z_max_mm=settings.z_max_mm,
                    step_mm=settings.field_line_step_mm,
                    max_steps=settings.max_field_steps,
                )
            elif settings.trajectory_mode is TrajectoryMode.LEGACY_RK4:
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
            else:
                result = source_exact_trajectory(
                    position,
                    velocity,
                    context.field,
                    context.potential,
                    well,
                    z_min_mm=settings.z_min_mm,
                    z_max_mm=settings.z_max_mm,
                    time_step_multiplier=settings.time_step_cyclotron_multiplier,
                    max_steps=settings.max_field_steps,
                )
            counts[result.status] += 1
            if progress is not None and (
                index == settings.n_vertices or index % max(1, settings.n_vertices // 100) == 0
            ):
                progress(index, settings.n_vertices)

    trapped = counts[TrajectoryStatus.TRAPPED]
    fraction = trapped / settings.n_vertices if settings.n_vertices else np.nan
    uncertainty = float(
        fixed_vertex_fraction_uncertainty(np.array(trapped), np.array(settings.n_vertices))
    )
    historical_uncertainty = float(
        source_fraction_uncertainty(np.array(trapped), np.array(settings.n_vertices))
    )
    return SimulationResult(
        trap_kind=configuration.definition.kind,
        central_electrodes=configuration.central_electrodes,
        case_id=case_id,
        seed=settings.seed,
        vertices=settings.n_vertices,
        trapped=trapped,
        escaped_upstream=counts[TrajectoryStatus.ESCAPED_UPSTREAM],
        escaped_downstream=counts[TrajectoryStatus.ESCAPED_DOWNSTREAM],
        invalid=counts[TrajectoryStatus.INVALID],
        trapped_fraction=float(fraction),
        statistical_uncertainty=float(uncertainty),
        metadata={
            **configuration_metadata(configuration),
            "trajectory_mode": settings.trajectory_mode.value,
            "initialization_mode": settings.initialization_mode.value,
            "event_sampling_mode": settings.event_sampling_mode.value,
            "source_domain_mode": settings.source_domain_mode.value,
            "case_description": case.description,
            "source_compatibility": settings.trajectory_mode
            is TrajectoryMode.HISTORICAL_SOURCE_RK4,
            "strict_source_quirks": settings.strict_source_quirks,
            "spatial_completion_enabled": settings.allow_spatial_completion,
            "beam_probability_convention": (
                context.beam_profile.probability_convention
                if context.beam_profile is not None
                else "line"
            ),
            "field_domain_rejected_proposals": domain_rejections,
            "spatial_completion_count": spatial_completion_count,
            "stopping_rule": "fixed_vertices",
            "uncertainty_method": "binomial_fixed_vertices_delta",
            "historical_source_count_uncertainty": historical_uncertainty,
        },
    )


def run_until_trapped(
    configuration: TrapConfiguration,
    case_id: int,
    context: SimulationContext,
    target_trapped: int,
    settings: SimulationSettings | None = None,
    *,
    batch_size: int = 10_000,
    progress: Callable[[int, int], None] | None = None,
    batch_observer: SourceBatchObserver | None = None,
    case_override: MonteCarloCase | None = None,
) -> SimulationResult:
    """Run with a fixed-trapped-count stopping rule.

    Events are processed in their sampled order and the run stops exactly when
    ``target_trapped`` protons have been classified as trapped. ``batch_size`` only
    controls vectorized random-number generation; unprocessed events in the final
    batch are discarded and are not counted as vertices.
    """
    if target_trapped <= 0 or batch_size <= 0:
        raise ValueError("target_trapped and batch_size must be positive")
    base = settings or SimulationSettings()
    case = case_override or get_case(configuration.definition.kind, case_id)
    if case.beam_mode is BeamMode.PROFILE and context.beam_profile is None:
        raise ValueError(f"case {case_id} requires a beam profile")
    configuration = configuration_for_case(configuration, case)

    rng = np.random.default_rng(base.seed)
    if context.recoil_spectrum is not None:
        spectrum = context.recoil_spectrum
    elif base.event_sampling_mode is EventSamplingMode.HISTORICAL_SOURCE:
        spectrum = build_historical_source_recoil_spectrum()
    elif base.event_sampling_mode is EventSamplingMode.THESIS_VALIDATED:
        spectrum = build_dissertation_recoil_spectrum()
    else:
        spectrum = build_recoil_spectrum()
    counts = {status: 0 for status in TrajectoryStatus}
    processed = 0
    domain_rejections = 0
    spatial_completion_count = 0
    well = well_geometry(configuration)
    if progress is not None:
        progress(0, target_trapped)

    while counts[TrajectoryStatus.TRAPPED] < target_trapped:
        if processed >= max(100000, 1000 * target_trapped):
            raise ValueError(
                "Trapping too rare for this target. Inspect a fixed vertex sample first."
            )
        positions, velocities, energies, rejected = sample_population_in_field_domain(
            case,
            SimulationContext(
                field=context.field,
                potential=context.potential,
                beam_profile=context.beam_profile,
                recoil_spectrum=spectrum,
            ),
            base,
            rng,
            batch_size,
        )
        domain_rejections += rejected

        if base.trajectory_mode is TrajectoryMode.CHAPTER5_RK4:
            source_batch = run_source_rk4_batch(
                positions,
                velocities,
                context.field,
                context.potential,
                well,
                z_min_mm=base.z_min_mm,
                z_max_mm=base.z_max_mm,
                time_step_multiplier=base.time_step_cyclotron_multiplier,
                max_steps=base.max_field_steps,
                allow_spatial_completion=base.allow_spatial_completion,
            )
            batch_statuses = source_batch.status
        else:
            source_batch = None
            batch_statuses = None

        used_in_batch = 0
        if batch_statuses is not None:
            # The equal-time RK4 kernel has already classified the entire vector
            # batch. Locate the exact target-trapped stopping event without a
            # second Python loop over every proton.
            needed = target_trapped - counts[TrajectoryStatus.TRAPPED]
            trapped_indices = np.flatnonzero(batch_statuses == TrajectoryStatus.TRAPPED.value)
            used_in_batch = (
                int(trapped_indices[needed - 1]) + 1
                if trapped_indices.size >= needed
                else int(batch_statuses.size)
            )
            used_statuses = batch_statuses[:used_in_batch]
            for event_status in TrajectoryStatus:
                counts[event_status] += int(np.count_nonzero(used_statuses == event_status.value))
            processed += used_in_batch
        else:
            for batch_index, (position, velocity) in enumerate(
                zip(positions, velocities, strict=True)
            ):
                if base.trajectory_mode is TrajectoryMode.EFFECTIVE_POTENTIAL:
                    result = classify_effective_potential(
                        position,
                        velocity,
                        context.field,
                        context.potential,
                        initialization_mode=base.initialization_mode,
                        z_min_mm=base.z_min_mm,
                        z_max_mm=base.z_max_mm,
                        step_mm=base.field_line_step_mm,
                        max_steps=base.max_field_steps,
                    )
                elif base.trajectory_mode is TrajectoryMode.LEGACY_RK4:
                    result = classify_legacy_rk4(
                        position,
                        velocity,
                        context.field,
                        context.potential,
                        initialization_mode=base.initialization_mode,
                        z_min_mm=base.z_min_mm,
                        z_max_mm=base.z_max_mm,
                        time_step_multiplier=base.time_step_cyclotron_multiplier,
                        max_steps=base.max_field_steps,
                    )
                elif base.trajectory_mode is TrajectoryMode.HISTORICAL_SOURCE_RK4:
                    result = source_exact_trajectory(
                        position,
                        velocity,
                        context.field,
                        context.potential,
                        well,
                        z_min_mm=base.z_min_mm,
                        z_max_mm=base.z_max_mm,
                        time_step_multiplier=base.time_step_cyclotron_multiplier,
                        max_steps=base.max_field_steps,
                    )
                event_status = result.status
                counts[event_status] += 1
                processed += 1
                used_in_batch = batch_index + 1
                if counts[TrajectoryStatus.TRAPPED] >= target_trapped:
                    break
        if batch_observer is not None and source_batch is not None and used_in_batch:
            batch_observer(
                positions[:used_in_batch].copy(),
                velocities[:used_in_batch].copy(),
                energies[:used_in_batch].copy(),
                _slice_source_batch(source_batch, used_in_batch),
            )
        if source_batch is not None and used_in_batch:
            spatial_completion_count += int(
                np.count_nonzero(source_batch.spatially_completed[:used_in_batch])
            )
        if counts[TrajectoryStatus.INVALID]:
            raise ValueError(
                "Unresolved trajectories in the stopping sample. Check grid coverage and step limit before continuing."
            )
        # Report every completed vector batch.  Percentage-only milestones make
        # thesis-scale targets appear frozen for minutes because the first 1%
        # can itself contain millions of trapped protons.
        if progress is not None:
            progress(counts[TrajectoryStatus.TRAPPED], target_trapped)

    fraction = target_trapped / processed if processed else np.nan
    uncertainty = float(
        fixed_trapped_fraction_uncertainty(np.array(target_trapped), np.array(processed))
    )
    historical_uncertainty = float(
        source_fraction_uncertainty(np.array(target_trapped), np.array(processed))
    )
    return SimulationResult(
        trap_kind=configuration.definition.kind,
        central_electrodes=configuration.central_electrodes,
        case_id=case.case_id,
        seed=base.seed,
        vertices=processed,
        trapped=target_trapped,
        escaped_upstream=counts[TrajectoryStatus.ESCAPED_UPSTREAM],
        escaped_downstream=counts[TrajectoryStatus.ESCAPED_DOWNSTREAM],
        invalid=counts[TrajectoryStatus.INVALID],
        trapped_fraction=float(fraction),
        statistical_uncertainty=float(uncertainty),
        metadata={
            **configuration_metadata(configuration),
            "trajectory_mode": base.trajectory_mode.value,
            "initialization_mode": base.initialization_mode.value,
            "event_sampling_mode": base.event_sampling_mode.value,
            "source_domain_mode": base.source_domain_mode.value,
            "case_description": case.description,
            "stopping_rule": "fixed_trapped_count",
            "target_trapped": target_trapped,
            "batch_size": batch_size,
            "source_compatibility": base.trajectory_mode is TrajectoryMode.HISTORICAL_SOURCE_RK4,
            "scientific_method": "nachtmann_guiding_center_rk4",
            "strict_source_quirks": base.strict_source_quirks,
            "spatial_completion_enabled": base.allow_spatial_completion,
            "beam_probability_convention": (
                context.beam_profile.probability_convention
                if context.beam_profile is not None
                else "line"
            ),
            "field_domain_rejected_proposals": domain_rejections,
            "spatial_completion_count": spatial_completion_count,
            "uncertainty_method": "negative_binomial_fixed_trapped_delta",
            "historical_source_count_uncertainty": historical_uncertainty,
        },
    )


def field_coverage(
    case: MonteCarloCase,
    context: SimulationContext,
    settings: SimulationSettings,
    well: WellGeometry,
    *,
    failures: list[dict] | None = None,
) -> dict[str, int | float | None]:
    """Keep every proposal. Bracket the result without extrapolation or replacement."""
    if context.beam_profile is None:
        raise ValueError("The coverage check requires an image profile.")
    if settings.trajectory_mode != TrajectoryMode.CHAPTER5_RK4:
        raise ValueError("Coverage checks use the equal-time integrator")
    rng = np.random.default_rng(settings.seed)
    grid = context.field
    guard = getattr(grid, "transport_contains", grid.contains)
    n = settings.n_vertices
    counts = {status.value: 0 for status in TrajectoryStatus}
    flags = outside = 0
    stages = np.zeros(7, dtype=int)
    last_outside = missing_last = 0
    maxima = np.full(4, np.nan)

    def abs_xy(coords):
        return np.max(np.abs(coords[:, :2]), axis=1)

    for start in range(0, n, 25000):
        x, v, _ = sample_population(case, context, settings, rng, min(n - start, 25000))
        b = run_source_rk4_batch(
            x,
            v,
            grid,
            context.potential,
            well,
            z_min_mm=settings.z_min_mm,
            z_max_mm=settings.z_max_mm,
            time_step_multiplier=settings.time_step_cyclotron_multiplier,
            max_steps=settings.max_field_steps,
            allow_spatial_completion=False,
        )
        flags += int(np.count_nonzero(~(guard(x) & guard(b.guiding_center_mm))))
        outside += int(np.count_nonzero(~grid.contains(x)))
        if failures is not None:
            for j in np.flatnonzero(b.status == TrajectoryStatus.INVALID.value):
                scale = 1.0
                if case.divergent_beam:
                    scale = scale_radius_for_divergence(
                        np.array([1.0]),
                        x[j : j + 1, 2],
                        upstream_radius_mm=settings.upstream_radius_mm,
                        divergence_angle_rad=settings.divergence_angle_rad,
                        upstream_z_mm=settings.reference_z_upstream_mm,
                    )[0]
                row = dict(
                    vertex=start + int(j),
                    stage=int(b.field_exit_stage[j]),
                    reason=b.messages[j],
                    source_radius_mm=float(np.hypot(*x[j, :2]) / scale),
                    max_rk_xy_mm=float(b.max_abs_xy_mm[j]),
                )
                for name, coords in (
                    ("birth", x[j]),
                    ("center", b.guiding_center_mm[j]),
                    ("last", b.last_position_mm[j]),
                ):
                    for label, value in zip("xyz", coords, strict=True):
                        row[f"{name}_{label}_mm"] = float(value)
                failures.append(
                    {
                        key: (None if isinstance(val, float) and not np.isfinite(val) else val)
                        for key, val in row.items()
                    }
                )
        stages += np.bincount(b.field_exit_stage, minlength=7)
        last = b.last_position_mm
        finite = np.all(np.isfinite(last), axis=1)
        missing_last += int(np.sum(~finite))
        if finite.any():
            last_outside += int(np.sum(~grid.contains(last[finite])))
        for i, a in enumerate(
            (abs_xy(x), abs_xy(b.guiding_center_mm), b.max_abs_xy_mm, abs_xy(last))
        ):
            maxima[i] = np.fmax(maxima[i], np.fmax.reduce(a))
        for kind in counts:
            counts[kind] += int(np.count_nonzero(b.status == kind))
    if sum(counts.values()) != n:
        raise RuntimeError("Unclassified trajectory in coverage check")
    return dict(
        vertices=n,
        **counts,
        p_low=counts["trapped"] / n,
        p_high=(counts["trapped"] + counts["invalid"]) / n,
        guard_flags=flags,
        births_outside_grid=outside,
        centers_outside_grid=int(stages[2]),
        rk_outside_grid=int(sum(stages[3:])),
        last_outside_grid=last_outside,
        missing_last=missing_last,
        field_failures=int(sum(stages[1:])),
        other_invalid=int(counts["invalid"] - sum(stages[1:])),
        excluded_probability=context.beam_profile.excluded_probability
        if case.beam_mode is BeamMode.PROFILE
        else 0.0,
        max_birth_xy_mm=float(maxima[0]) if np.isfinite(maxima[0]) else None,
        max_center_xy_mm=float(maxima[1]) if np.isfinite(maxima[1]) else None,
        max_rk_xy_mm=float(maxima[2]) if np.isfinite(maxima[2]) else None,
        max_last_xy_mm=float(maxima[3]) if np.isfinite(maxima[3]) else None,
        seed=settings.seed,
        case_id=case.case_id,
        angle_rad=settings.divergence_angle_rad if case.divergent_beam else 0.0,
        reference_z_mm=settings.reference_z_upstream_mm,
        door_low_mm=well.door_low_mm,
        mirror_high_mm=well.mirror_high_mm,
    )
