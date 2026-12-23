from __future__ import annotations

import numpy as np
import pytest

from bl2_trap.bfield import UniformMagneticField
from bl2_trap.cases import get_case
from bl2_trap.geometry import MARK_III
from bl2_trap.models import (
    BeamProfile,
    DimensionSource,
    EventSamplingMode,
    SimulationSettings,
    SourceDomainMode,
    TrajectoryMode,
    TrapConfiguration,
)
from bl2_trap.simulation import (
    SimulationContext,
    configuration_for_case,
    run_simulation,
    sample_population,
    validate_case_configuration,
)


class ZeroPotential:
    def value_v(self, xyz_mm: np.ndarray) -> float:
        return 0.0


def _beam_profile() -> BeamProfile:
    return BeamProfile(
        radius_mm=np.array([0.0, 1.0, 2.0]),
        intensity=np.array([1.0, 0.7, 0.1]),
        radial_pdf=np.array([0.55, 0.35, 0.10]),
        radial_cdf=np.array([0.55, 0.90, 1.0]),
        centroid_x_px=0.0,
        centroid_y_px=0.0,
        pixel_size_mm=0.2,
        background=0.0,
        probability_convention="legacy_intensity",
    )


def test_measured_case_requires_both_length_arrays() -> None:
    lengths = tuple([18.6] * MARK_III.total_electrodes)
    incomplete = TrapConfiguration(MARK_III, 2, electrode_lengths_mm=lengths)
    case = get_case(MARK_III.kind, 5)
    with pytest.raises(ValueError, match="published or user-supplied"):
        validate_case_configuration(incomplete, case)
    context = SimulationContext(
        UniformMagneticField(4.57),
        ZeroPotential(),
        beam_profile=_beam_profile(),
    )
    with pytest.raises(ValueError, match="published or user-supplied"):
        run_simulation(incomplete, 5, context, SimulationSettings(n_vertices=2))


def test_uniform_case_removes_measured_arrays_from_its_geometry() -> None:
    lengths = tuple([18.6] * MARK_III.total_electrodes)
    gaps = tuple([0.3] * (MARK_III.total_electrodes - 1))
    entered = TrapConfiguration(
        MARK_III,
        2,
        electrode_lengths_mm=lengths,
        separations_mm=gaps,
        dimension_source=DimensionSource.USER_SUPPLIED,
    )
    resolved = configuration_for_case(entered, get_case(MARK_III.kind, 1))
    assert resolved.electrode_lengths_mm is None
    assert resolved.separations_mm is None
    assert resolved.dimension_source is DimensionSource.NOMINAL


def test_divergence_is_applied_only_to_divergent_profile_cases(monkeypatch) -> None:
    import bl2_trap.simulation as simulation

    monkeypatch.setattr(
        simulation,
        "sample_radius_rejection",
        lambda profile, size, rng: np.full(size, 1.25, dtype=float),
    )
    context = SimulationContext(
        UniformMagneticField(4.57),
        ZeroPotential(),
        beam_profile=_beam_profile(),
    )
    settings = SimulationSettings(
        n_vertices=6,
        seed=19,
        z_min_mm=40.0,
        z_max_mm=360.0,
        upstream_radius_mm=3.31,
        divergence_angle_rad=0.0021,
        reference_z_upstream_mm=400.0,
        event_sampling_mode=EventSamplingMode.THESIS_VALIDATED,
    )
    nondivergent, _, _ = sample_population(
        get_case(MARK_III.kind, 3),
        context,
        settings,
        np.random.default_rng(settings.seed),
        settings.n_vertices,
    )
    divergent, _, _ = sample_population(
        get_case(MARK_III.kind, 4),
        context,
        settings,
        np.random.default_rng(settings.seed),
        settings.n_vertices,
    )
    base_radius = np.linalg.norm(nondivergent[:, :2], axis=1)
    divergent_radius = np.linalg.norm(divergent[:, :2], axis=1)
    expected_scale = 1.0 + (
        (settings.reference_z_upstream_mm - nondivergent[:, 2])
        * np.tan(settings.divergence_angle_rad)
        / settings.upstream_radius_mm
    )
    assert base_radius == pytest.approx(np.full(settings.n_vertices, 1.25))
    assert divergent[:, 2] == pytest.approx(nondivergent[:, 2])
    assert divergent_radius == pytest.approx(base_radius * expected_scale)


def test_fast_backend_honors_reference_event_sampler(monkeypatch) -> None:
    import bl2_trap.simulation as simulation
    from bl2_trap.fast_simulation import _sample_vertices_and_velocities

    calls = {"radius": 0, "spectrum": 0}

    def fake_radius(profile, size, rng):
        del profile, rng
        calls["radius"] += 1
        return np.zeros(size)

    original_spectrum = simulation.build_historical_source_recoil_spectrum

    def fake_spectrum(*args, **kwargs):
        calls["spectrum"] += 1
        return original_spectrum(2001)

    monkeypatch.setattr(simulation, "sample_radius_rejection", fake_radius)
    monkeypatch.setattr(simulation, "build_historical_source_recoil_spectrum", fake_spectrum)
    settings = SimulationSettings(
        n_vertices=5,
        event_sampling_mode=EventSamplingMode.HISTORICAL_SOURCE,
    )
    configuration = TrapConfiguration(MARK_III, 2)
    context = SimulationContext(
        UniformMagneticField(4.57),
        ZeroPotential(),
        beam_profile=_beam_profile(),
    )
    positions, velocities = _sample_vertices_and_velocities(
        configuration,
        4,
        context,
        settings,
        np.random.default_rng(9),
        5,
    )
    assert positions.shape == velocities.shape == (5, 3)
    assert calls == {"radius": 1, "spectrum": 1}


def test_small_line_beam_run_is_reproducible() -> None:
    configuration = TrapConfiguration(MARK_III, 2)
    context = SimulationContext(UniformMagneticField(4.57), ZeroPotential())
    settings = SimulationSettings(
        n_vertices=20,
        seed=711,
        field_line_step_mm=5.0,
        max_field_steps=200,
        trajectory_mode=TrajectoryMode.EFFECTIVE_POTENTIAL,
        event_sampling_mode=EventSamplingMode.THESIS_VALIDATED,
    )
    first = run_simulation(configuration, 1, context, settings)
    second = run_simulation(configuration, 1, context, settings)
    assert first.as_dict() == second.as_dict()
    assert first.trapped == 0
    assert first.invalid == 0
    assert first.escaped_upstream + first.escaped_downstream == 20
    assert first.metadata["source_compatibility"] is False


def test_production_and_historical_source_trajectory_modes_are_not_enum_aliases() -> None:
    assert TrajectoryMode.CHAPTER5_RK4 is not TrajectoryMode.HISTORICAL_SOURCE_RK4
    assert TrajectoryMode.CHAPTER5_RK4.value == "chapter5_rk4"
    assert TrajectoryMode.HISTORICAL_SOURCE_RK4.value == "historical_source_rk4"


def test_thesis_sampler_is_nonrelativistic_and_source_sampler_is_forensic() -> None:
    from bl2_trap.constants import PHYSICAL_CONSTANTS
    from bl2_trap.recoil import build_dissertation_recoil_spectrum
    from bl2_trap.simulation import sample_population

    energy = 750.0
    spectrum = build_dissertation_recoil_spectrum(2_001)
    spectrum = type(spectrum)(
        energy_ev=np.array([energy, energy + 1.0]),
        pdf_per_ev=np.array([1.0, 0.0]),
        cdf=np.array([0.0, 1.0]),
        endpoint_ev=energy + 1.0,
        peak_energy_ev=energy,
    )
    configuration = TrapConfiguration(MARK_III, 2)
    case = get_case(configuration.definition.kind, 1)
    context = SimulationContext(
        UniformMagneticField(4.57), ZeroPotential(), recoil_spectrum=spectrum
    )
    thesis = SimulationSettings(
        n_vertices=1, event_sampling_mode=EventSamplingMode.THESIS_VALIDATED
    )
    _, velocity, sampled = sample_population(case, context, thesis, np.random.default_rng(2), 1)
    reconstructed = (
        0.5
        * PHYSICAL_CONSTANTS.proton_mass_kg
        * float(np.dot(velocity[0], velocity[0]))
        / PHYSICAL_CONSTANTS.proton_charge_c
    )
    assert reconstructed == pytest.approx(sampled[0], rel=2e-15)

    source = SimulationSettings(
        n_vertices=1, event_sampling_mode=EventSamplingMode.HISTORICAL_SOURCE
    )
    _, source_velocity, source_sampled = sample_population(
        case, context, source, np.random.default_rng(2), 1
    )
    source_reconstructed = (
        0.5
        * PHYSICAL_CONSTANTS.proton_mass_kg
        * float(np.dot(source_velocity[0], source_velocity[0]))
        / PHYSICAL_CONSTANTS.proton_charge_c
    )
    assert source_reconstructed < source_sampled[0]


def test_fixed_trapped_stopping_rule_stops_exactly() -> None:
    from bl2_trap.simulation import run_until_trapped

    class SquareWellPotential:
        def value_v(self, xyz_mm: np.ndarray) -> float:
            z = float(np.asarray(xyz_mm)[2])
            return 800.0 if z <= 100.0 or z >= 300.0 else 0.0

    configuration = TrapConfiguration(MARK_III, 2)
    context = SimulationContext(UniformMagneticField(4.57), SquareWellPotential())
    # Case 1 samples vertices over the full 0-400 mm domain, so not every event is trapped;
    # the key regression is that the counter stops at the exact target.
    progress_updates: list[tuple[int, int]] = []
    result = run_until_trapped(
        configuration,
        1,
        context,
        target_trapped=5,
        settings=SimulationSettings(
            seed=44,
            field_line_step_mm=2.0,
            max_field_steps=300,
            trajectory_mode=TrajectoryMode.EFFECTIVE_POTENTIAL,
            event_sampling_mode=EventSamplingMode.THESIS_VALIDATED,
        ),
        batch_size=16,
        progress=lambda done, total: progress_updates.append((done, total)),
    )
    assert result.trapped == 5
    assert result.vertices >= 5
    assert result.metadata["stopping_rule"] == "fixed_trapped_count"
    assert result.metadata["uncertainty_method"] == "negative_binomial_fixed_trapped_delta"
    assert result.metadata["electrode_group_label"] == "1,2 | 3,4 | 5,6"
    assert progress_updates[0] == (0, 5)
    assert progress_updates[-1] == (5, 5)


def test_fixed_target_run_accepts_explicit_field_recipe_override() -> None:
    from bl2_trap.models import BeamMode, FieldMode, LengthMode, MonteCarloCase
    from bl2_trap.simulation import run_until_trapped

    class SquareWellPotential:
        def value_v(self, xyz_mm: np.ndarray) -> float:
            z = float(np.asarray(xyz_mm)[2])
            return 800.0 if z <= 100.0 or z >= 300.0 else 0.0

    override = MonteCarloCase(
        case_id=99,
        field_mode=FieldMode.CALCULATED,
        beam_mode=BeamMode.LINE,
        divergent_beam=False,
        length_mode=LengthMode.UNIFORM,
        description="Selected uploaded calculated-field dataset",
    )
    result = run_until_trapped(
        TrapConfiguration(MARK_III, 2),
        99,
        SimulationContext(UniformMagneticField(4.57), SquareWellPotential()),
        target_trapped=2,
        settings=SimulationSettings(
            seed=12,
            field_line_step_mm=2.0,
            max_field_steps=300,
            trajectory_mode=TrajectoryMode.EFFECTIVE_POTENTIAL,
        ),
        batch_size=8,
        case_override=override,
    )
    assert result.trapped == 2
    assert result.case_id == 99
    assert result.metadata["case_description"] == override.description


def test_strict_source_domain_stops_instead_of_conditioning_distribution(monkeypatch) -> None:
    import bl2_trap.simulation as simulation

    class HalfDomainField(UniformMagneticField):
        def transport_contains(self, xyz_mm):
            points = np.asarray(xyz_mm, dtype=float)
            scalar = points.ndim == 1
            points = np.atleast_2d(points)
            mask = points[:, 0] <= 0.0
            return bool(mask[0]) if scalar else mask

    monkeypatch.setattr(
        simulation,
        "sample_population",
        lambda *args, **kwargs: (
            np.array([[1.0, 0.0, 200.0], [-1.0, 0.0, 200.0]]),
            np.array([[0.0, 0.0, 1.0e5], [0.0, 0.0, 1.0e5]]),
            np.array([100.0, 100.0]),
        ),
    )
    with pytest.raises(ValueError, match="Strict scientific mode never conditions"):
        simulation.sample_population_in_field_domain(
            get_case(MARK_III.kind, 1),
            SimulationContext(HalfDomainField(4.57), ZeroPotential()),
            SimulationSettings(n_vertices=2, source_domain_mode=SourceDomainMode.STRICT),
            np.random.default_rng(1),
            2,
        )


def test_conditional_domain_replaces_only_unsupported_proposals(monkeypatch) -> None:
    import bl2_trap.simulation as simulation

    class HalfDomainField(UniformMagneticField):
        def transport_contains(self, xyz_mm):
            points = np.atleast_2d(np.asarray(xyz_mm, dtype=float))
            mask = points[:, 0] <= 0.0
            return bool(mask[0]) if np.asarray(xyz_mm).ndim == 1 else mask

    calls: list[int] = []

    def proposals(*args, **kwargs):
        n = int(args[-1])
        calls.append(n)
        if len(calls) == 1:
            positions = np.array([[-1.0, 0.0, 200.0], [1.0, 0.0, 200.0]])
        else:
            positions = np.array([[-2.0, 0.0, 200.0]])
        velocities = np.tile(np.array([0.0, 0.0, 1.0e5]), (n, 1))
        energies = np.full(n, 100.0)
        return positions[:n], velocities, energies

    monkeypatch.setattr(simulation, "sample_population", proposals)
    positions, _, _, rejected = simulation.sample_population_in_field_domain(
        get_case(MARK_III.kind, 1),
        SimulationContext(HalfDomainField(4.57), ZeroPotential()),
        SimulationSettings(n_vertices=2, source_domain_mode=SourceDomainMode.CONDITIONAL),
        np.random.default_rng(1),
        2,
        maximum_rejected_fraction=0.5,
    )
    assert calls == [2, 1]
    assert rejected == 1
    assert positions[:, 0].tolist() == [-1.0, -2.0]


def test_vectorized_backend_matches_scalar_reference_for_square_well() -> None:
    from bl2_trap.fast_simulation import run_simulation_fast

    class VectorSquareWell:
        def contains(self, xyz_mm: np.ndarray) -> np.ndarray | bool:
            points = np.asarray(xyz_mm)
            return True if points.ndim == 1 else np.ones(points.shape[0], dtype=bool)

        def value_v(self, xyz_mm: np.ndarray) -> np.ndarray | float:
            points = np.asarray(xyz_mm, dtype=float)
            scalar = points.ndim == 1
            points = np.atleast_2d(points)
            values = np.where((points[:, 2] <= 100.0) | (points[:, 2] >= 300.0), 800.0, 0.0)
            return float(values[0]) if scalar else values

    configuration = TrapConfiguration(MARK_III, 2)
    context = SimulationContext(UniformMagneticField(4.57), VectorSquareWell())
    settings = SimulationSettings(
        n_vertices=100,
        seed=711,
        field_line_step_mm=1.0,
        max_field_steps=500,
        trajectory_mode=TrajectoryMode.EFFECTIVE_POTENTIAL,
        event_sampling_mode=EventSamplingMode.THESIS_VALIDATED,
    )
    scalar = run_simulation(configuration, 1, context, settings)
    fast = run_simulation_fast(configuration, 1, context, settings, batch_size=100)
    assert fast.trapped == scalar.trapped
    assert fast.escaped_upstream == scalar.escaped_upstream
    assert fast.escaped_downstream == scalar.escaped_downstream
    assert fast.invalid == scalar.invalid


def test_historical_source_mode_runs_through_scalar_orchestrator() -> None:
    from bl2_trap.models import TrajectoryMode
    from bl2_trap.recoil import build_historical_source_recoil_spectrum

    configuration = TrapConfiguration(MARK_III, 2)
    context = SimulationContext(
        UniformMagneticField(4.5749),
        ZeroPotential(),
        recoil_spectrum=build_historical_source_recoil_spectrum(2_001),
    )
    settings = SimulationSettings(
        n_vertices=5,
        seed=711,
        trajectory_mode=TrajectoryMode.HISTORICAL_SOURCE_RK4,
        max_field_steps=200,
    )
    first = run_simulation(configuration, 1, context, settings)
    second = run_simulation(configuration, 1, context, settings)
    assert first.as_dict() == second.as_dict()
    assert first.metadata["source_compatibility"] is True
    assert first.vertices == 5
    assert first.trapped + first.escaped_upstream + first.escaped_downstream + first.invalid == 5


def test_source_rk4_does_not_force_ipf_divergence_when_strict_quirks_are_off(monkeypatch) -> None:
    import bl2_trap.simulation as simulation
    from bl2_trap.models import BeamProfile, TrajectoryMode
    from bl2_trap.trajectory import TrajectoryResult, TrajectoryStatus

    profile = BeamProfile(
        radius_mm=np.array([0.0, 1.0, 2.0]),
        intensity=np.array([1.0, 1.0, 0.2]),
        radial_pdf=np.array([0.45, 0.45, 0.10]),
        radial_cdf=np.array([0.45, 0.90, 1.0]),
        centroid_x_px=0.0,
        centroid_y_px=0.0,
        pixel_size_mm=0.2,
        background=0.0,
        probability_convention="legacy_intensity",
    )
    context = SimulationContext(UniformMagneticField(4.57), ZeroPotential(), beam_profile=profile)
    configuration = TrapConfiguration(MARK_III, 2)

    def forbidden_source_radius(*args, **kwargs):
        raise AssertionError(
            "historical 0.120/mixed-unit radius override was called while strict_source_quirks=False"
        )

    monkeypatch.setattr(simulation, "source_exact_radius_scale", forbidden_source_radius)
    monkeypatch.setattr(
        simulation,
        "source_exact_trajectory",
        lambda *args, **kwargs: TrajectoryResult(
            TrajectoryStatus.ESCAPED_UPSTREAM, False, False, 1, 1, 0.0, "test"
        ),
    )
    settings = SimulationSettings(
        n_vertices=4,
        seed=3,
        trajectory_mode=TrajectoryMode.HISTORICAL_SOURCE_RK4,
        divergence_angle_rad=0.001234,
        upstream_radius_mm=3.7,
        max_field_steps=123,
        strict_source_quirks=False,
    )
    result = run_simulation(configuration, 4, context, settings)
    assert result.vertices == 4
    assert result.metadata["strict_source_quirks"] is False


def test_source_rk4_strict_mode_is_explicit_and_max_steps_is_not_overridden(monkeypatch) -> None:
    import bl2_trap.simulation as simulation
    from bl2_trap.models import TrajectoryMode
    from bl2_trap.trajectory import TrajectoryResult, TrajectoryStatus

    configuration = TrapConfiguration(MARK_III, 2)
    context = SimulationContext(UniformMagneticField(4.5749), ZeroPotential())
    seen: list[int] = []

    def fake_trajectory(*args, **kwargs):
        seen.append(int(kwargs["max_steps"]))
        return TrajectoryResult(TrajectoryStatus.ESCAPED_UPSTREAM, False, False, 1, 1, 0.0, "test")

    monkeypatch.setattr(simulation, "source_exact_trajectory", fake_trajectory)
    settings = SimulationSettings(
        n_vertices=3,
        seed=4,
        trajectory_mode=TrajectoryMode.HISTORICAL_SOURCE_RK4,
        max_field_steps=321,
        strict_source_quirks=True,
    )
    result = run_simulation(configuration, 1, context, settings)
    assert seen == [321, 321, 321]
    assert result.metadata["strict_source_quirks"] is True


def test_event_sampling_mode_is_independent_of_trajectory_engine(monkeypatch) -> None:
    """Changing the trajectory engine must not silently change event generation."""
    import bl2_trap.simulation as simulation
    from bl2_trap.models import BeamProfile, EventSamplingMode, TrajectoryMode
    from bl2_trap.trajectory import TrajectoryResult, TrajectoryStatus

    profile = BeamProfile(
        radius_mm=np.array([0.0, 1.0, 2.0]),
        intensity=np.array([1.0, 0.7, 0.1]),
        radial_pdf=np.array([0.55, 0.35, 0.10]),
        radial_cdf=np.array([0.55, 0.90, 1.0]),
        centroid_x_px=0.0,
        centroid_y_px=0.0,
        pixel_size_mm=0.2,
        background=0.0,
        probability_convention="legacy_intensity",
    )
    context = SimulationContext(UniformMagneticField(4.57), ZeroPotential(), beam_profile=profile)
    configuration = TrapConfiguration(MARK_III, 2)

    calls = {"source_radius": 0, "source_recoil": 0}

    def source_radius(*args, **kwargs):
        calls["source_radius"] += 1
        return np.zeros(kwargs.get("size", args[1] if len(args) > 1 else 1), dtype=float)

    original_source_spectrum = simulation.build_historical_source_recoil_spectrum

    def source_spectrum(*args, **kwargs):
        calls["source_recoil"] += 1
        return original_source_spectrum(2001)

    monkeypatch.setattr(simulation, "sample_radius_rejection", source_radius)
    monkeypatch.setattr(simulation, "build_historical_source_recoil_spectrum", source_spectrum)
    monkeypatch.setattr(
        simulation,
        "source_exact_trajectory",
        lambda *args, **kwargs: TrajectoryResult(
            TrajectoryStatus.ESCAPED_UPSTREAM, False, False, 1, 1, 0.0, "test"
        ),
    )

    thesis_events = SimulationSettings(
        n_vertices=3,
        seed=8,
        trajectory_mode=TrajectoryMode.HISTORICAL_SOURCE_RK4,
        event_sampling_mode=EventSamplingMode.THESIS_VALIDATED,
        max_field_steps=50,
    )
    run_simulation(configuration, 4, context, thesis_events)
    assert calls["source_radius"] > 0
    assert calls["source_recoil"] == 0
    thesis_radius_calls = calls["source_radius"]

    source_events = SimulationSettings(
        n_vertices=3,
        seed=8,
        trajectory_mode=TrajectoryMode.HISTORICAL_SOURCE_RK4,
        event_sampling_mode=EventSamplingMode.HISTORICAL_SOURCE,
        max_field_steps=50,
    )
    run_simulation(configuration, 4, context, source_events)
    assert calls["source_radius"] > thesis_radius_calls
    assert calls["source_recoil"] > 0


def test_batched_source_rk4_matches_scalar_source_statuses() -> None:
    from bl2_trap.geometry import well_geometry
    from bl2_trap.historical_legacy import source_exact_trajectory
    from bl2_trap.source_rk4_batch import run_source_rk4_batch

    configuration = TrapConfiguration(MARK_III, 2)
    well = well_geometry(configuration)

    class VectorSquareWell:
        def contains(self, xyz_mm):
            points = np.asarray(xyz_mm)
            return True if points.ndim == 1 else np.ones(points.shape[0], dtype=bool)

        def value_v(self, xyz_mm):
            points = np.asarray(xyz_mm, dtype=float)
            scalar = points.ndim == 1
            points = np.atleast_2d(points)
            values = np.where(
                (points[:, 2] <= well.mirror_high_mm) | (points[:, 2] >= well.door_low_mm),
                800.0,
                0.0,
            )
            return float(values[0]) if scalar else values

    rng = np.random.default_rng(41)
    positions = np.column_stack((np.zeros(200), np.zeros(200), rng.uniform(0.0, 400.0, 200)))
    velocities = rng.normal(size=(200, 3)) * 2.0e5
    field = UniformMagneticField(4.57)
    potential = VectorSquareWell()
    scalar = np.array(
        [
            source_exact_trajectory(
                position, velocity, field, potential, well, max_steps=5_000
            ).status.value
            for position, velocity in zip(positions, velocities, strict=True)
        ]
    )
    batch = run_source_rk4_batch(positions, velocities, field, potential, well, max_steps=5_000)
    assert np.array_equal(batch.status, scalar)


def test_spatial_completion_is_explicit_and_can_be_disabled() -> None:
    from bl2_trap.geometry import well_geometry
    from bl2_trap.source_rk4_batch import run_source_rk4_batch
    from bl2_trap.trajectory import TrajectoryStatus

    configuration = TrapConfiguration(MARK_III, 2)
    well = well_geometry(configuration)

    class VectorSquareWell:
        def contains(self, xyz_mm):
            points = np.asarray(xyz_mm)
            return True if points.ndim == 1 else np.ones(points.shape[0], dtype=bool)

        def value_v(self, xyz_mm):
            points = np.atleast_2d(np.asarray(xyz_mm, dtype=float))
            values = np.where(
                (points[:, 2] <= well.mirror_high_mm) | (points[:, 2] >= well.door_low_mm),
                800.0,
                0.0,
            )
            return float(values[0]) if np.asarray(xyz_mm).ndim == 1 else values

    position = np.array([[0.0, 0.0, well.center_mm]])
    velocity = np.array([[1.0e5, 0.0, 1.0e-9]])
    field = UniformMagneticField(4.57)
    completed = run_source_rk4_batch(
        position,
        velocity,
        field,
        VectorSquareWell(),
        well,
        max_steps=1,
        allow_spatial_completion=True,
    )
    literal = run_source_rk4_batch(
        position,
        velocity,
        field,
        VectorSquareWell(),
        well,
        max_steps=1,
        allow_spatial_completion=False,
    )
    assert completed.spatially_completed.tolist() == [True]
    assert literal.spatially_completed.tolist() == [False]
    assert literal.status.tolist() == [TrajectoryStatus.INVALID.value]
    assert "max_steps" in str(literal.messages[0])
