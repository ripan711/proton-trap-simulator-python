from __future__ import annotations

import numpy as np
import pytest

from bl2_trap.electrostatic import (
    BertramSeriesSettings,
    ElectrostaticPotential,
    QuadratureSettings,
    _bessel_ratio,
    auto_converged_direct_trap_potential_v,
    bertram_function,
    boundary_potential_v,
    converged_bertram_function,
    direct_trap_potential_v,
    fixed_kmax_region_probe,
    potential_diagnostics,
    sine_over_k,
    trap_potential_v,
)
from bl2_trap.geometry import MARK_II, MARK_III, well_geometry
from bl2_trap.models import TrapConfiguration


def test_sine_over_k_uses_the_exact_removable_limit() -> None:
    k = np.array([0.0, 1e-12, 0.05, 1.485])
    z = np.array([-12.5, 0.0, 37.0])
    evaluated = sine_over_k(k, z)
    assert evaluated[:, 0] == pytest.approx(z, abs=0.0)
    expected = np.empty_like(evaluated)
    expected[:, 0] = z
    expected[:, 1:] = np.sin(z[:, None] * k[None, 1:]) / k[None, 1:]
    assert evaluated == pytest.approx(expected, rel=2e-15, abs=2e-14)


def test_bessel_ratio_uses_literal_scipy_i0_in_validated_range() -> None:
    from scipy.special import i0

    from bl2_trap.electrostatic import _bessel_ratio_with_method

    k = np.linspace(0.0, 1.485, 101)
    radius = 9.0
    electrode_radius = 13.0
    direct = i0(k * radius) / i0(k * electrode_radius)
    assert _bessel_ratio(k, radius, electrode_radius) == pytest.approx(direct, rel=3e-15, abs=1e-15)
    _, method = _bessel_ratio_with_method(k, radius, electrode_radius)
    assert method == "scipy.special.i0_direct_ratio"


@pytest.mark.parametrize("voltage_v", [400.0, 800.0, 1250.0])
def test_automatic_literal_integral_converges_and_scales_with_voltage(voltage_v: float) -> None:
    well = well_geometry(TrapConfiguration(MARK_III, 8))
    points = np.asarray([well.center_mm, 0.5 * (well.door_low_mm + well.door_high_mm)])
    values, report = auto_converged_direct_trap_potential_v(
        0.0,
        points,
        well,
        MARK_III.inner_radius_mm,
        voltage_v,
    )
    reference = np.asarray(trap_potential_v(0.0, points, well, MARK_III.inner_radius_mm, voltage_v))
    assert np.asarray(values) == pytest.approx(reference, abs=report.acceptance_tolerance_v)
    assert report.k_max_per_mm == 4.0
    assert report.n_k == 32_769
    assert report.bessel_ratio_evaluation == "scipy.special.i0_direct_ratio"
    assert report.acceptance_tolerance_v == pytest.approx(abs(voltage_v) * 1.0e-10)


def test_automatic_literal_integral_extends_kmax_near_mark_iii_outer_radius() -> None:
    well = well_geometry(TrapConfiguration(MARK_III, 8))
    offset = 0.25
    points = np.asarray([well.mirror_low_mm + offset, well.center_mm, well.door_high_mm - offset])
    values, report = auto_converged_direct_trap_potential_v(
        12.0,
        points,
        well,
        MARK_III.inner_radius_mm,
        800.0,
    )
    reference = np.asarray(trap_potential_v(12.0, points, well, MARK_III.inner_radius_mm, 800.0))
    assert report.k_max_per_mm == 32.0
    assert report.n_k == 262_145
    assert np.asarray(values) == pytest.approx(reference, abs=8.0e-8)


def test_user_selected_kmax_probe_is_explicit_and_does_not_replace_auto_solution() -> None:
    well = well_geometry(TrapConfiguration(MARK_II, 3))
    converged = potential_diagnostics(well, MARK_II.inner_radius_mm, 800.0)
    low = fixed_kmax_region_probe(
        well,
        MARK_II.inner_radius_mm,
        800.0,
        k_max_per_mm=0.05,
        mirror_probe_z_mm=converged.on_axis_mirror_max_z_mm,
        door_probe_z_mm=converged.on_axis_door_max_z_mm,
    )
    high = fixed_kmax_region_probe(
        well,
        MARK_II.inner_radius_mm,
        800.0,
        k_max_per_mm=4.0,
        mirror_probe_z_mm=converged.on_axis_mirror_max_z_mm,
        door_probe_z_mm=converged.on_axis_door_max_z_mm,
    )
    assert low.n_k == 1_025
    assert high.n_k == 32_769
    assert abs(low.well_center_potential_v - converged.on_axis_well_center_v) > 1.0
    assert high.well_center_potential_v == pytest.approx(
        converged.on_axis_well_center_v, abs=8.0e-8
    )
    assert high.door_probe_potential_v == pytest.approx(converged.on_axis_door_max_v, abs=8.0e-8)


def test_wall_boundary_condition_is_exact() -> None:
    well = well_geometry(TrapConfiguration(MARK_III, 2))
    z = np.array(
        [
            well.mirror_low_mm - 1,
            0.5 * (well.mirror_low_mm + well.mirror_high_mm),
            well.center_mm,
            0.5 * (well.door_low_mm + well.door_high_mm),
            well.door_high_mm + 1,
        ]
    )
    expected = boundary_potential_v(z, well)
    calculated = trap_potential_v(MARK_III.inner_radius_mm, z, well, MARK_III.inner_radius_mm)
    assert np.array_equal(calculated, expected)


@pytest.mark.parametrize(
    ("definition", "central_electrodes", "expected_center_v"),
    [
        (MARK_II, 3, 2.4220052403),
        (MARK_II, 9, 0.000015077038),
        (MARK_III, 2, 2.1285068524),
        (MARK_III, 8, 3.8148472001e-8),
    ],
)
def test_potential_diagnostics_separate_surface_voltage_from_bore_solution(
    definition, central_electrodes, expected_center_v
) -> None:
    well = well_geometry(TrapConfiguration(definition, central_electrodes))
    probes = potential_diagnostics(well, definition.inner_radius_mm)
    assert probes.central_surface_boundary_v == 0.0
    assert probes.door_surface_boundary_v == definition.applied_voltage_v
    assert probes.mirror_surface_boundary_v == definition.applied_voltage_v
    assert probes.on_axis_well_center_v == pytest.approx(expected_center_v, rel=2e-9, abs=2e-12)
    assert 0.0 < probes.on_axis_door_center_v < definition.applied_voltage_v
    assert 0.0 < probes.on_axis_mirror_center_v < definition.applied_voltage_v
    assert probes.ideal_square_well_center_v == 0.0
    assert probes.ideal_square_well_door_v == definition.applied_voltage_v
    assert probes.ideal_square_well_mirror_v == definition.applied_voltage_v
    assert probes.on_axis_door_max_v >= probes.on_axis_door_center_v
    assert probes.on_axis_mirror_max_v >= probes.on_axis_mirror_center_v
    assert probes.door_max_barrier_above_center_v > 0.0
    assert probes.mirror_max_barrier_above_center_v > 0.0
    assert probes.direct_vs_residue_max_abs_difference_v < 1e-10
    assert probes.central_width_mm == pytest.approx(2.0 * well.half_width_mm)


def test_axis_potential_has_well_and_high_endcaps() -> None:
    well = well_geometry(TrapConfiguration(MARK_III, 2))
    settings = BertramSeriesSettings(n_modes=1_024)
    points = np.array(
        [
            0.5 * (well.mirror_low_mm + well.mirror_high_mm),
            well.center_mm,
            0.5 * (well.door_low_mm + well.door_high_mm),
        ]
    )
    values = trap_potential_v(0.0, points, well, MARK_III.inner_radius_mm, settings=settings)
    assert values[0] > 780.0
    assert abs(values[1]) < 5.0
    assert values[2] > 780.0
    assert values[0] == pytest.approx(values[2], rel=1e-8)


@pytest.mark.parametrize(
    ("definition", "central_electrodes"),
    [(MARK_II, 3), (MARK_III, 2)],
)
def test_default_grounded_region_is_near_zero_not_artificially_clamped(
    definition, central_electrodes
) -> None:
    well = well_geometry(TrapConfiguration(definition, central_electrodes))
    settings = BertramSeriesSettings(n_modes=1_024)
    center = float(
        trap_potential_v(
            0.0,
            well.center_mm,
            well,
            definition.inner_radius_mm,
            settings=settings,
        )
    )
    assert 0.0 < center < 0.01 * definition.applied_voltage_v
    wall_center = float(
        trap_potential_v(
            definition.inner_radius_mm,
            well.center_mm,
            well,
            definition.inner_radius_mm,
            settings=settings,
        )
    )
    assert wall_center == 0.0


def test_mark_ii_nominal_well_center_regression_matches_figure_5_2_geometry() -> None:
    """Catch any regression toward the reported, inconsistent ~98.8 V value."""
    settings = BertramSeriesSettings(n_modes=1_024)
    short = well_geometry(TrapConfiguration(MARK_II, 3))
    long = well_geometry(TrapConfiguration(MARK_II, 9))
    short_center = trap_potential_v(
        0.0, short.center_mm, short, MARK_II.inner_radius_mm, settings=settings
    )
    long_center = trap_potential_v(
        0.0, long.center_mm, long, MARK_II.inner_radius_mm, settings=settings
    )
    assert short.half_width_mm == pytest.approx(33.9)
    assert short_center == pytest.approx(2.4220052403, abs=2e-10)
    assert long.half_width_mm == pytest.approx(98.7)
    assert long_center == pytest.approx(0.000015077038, abs=2e-12)


def test_mark_iii_long_well_center_is_positive_and_cutoff_artifact_is_exposed() -> None:
    well = well_geometry(TrapConfiguration(MARK_III, 8))
    converged = trap_potential_v(0.0, well.center_mm, well, MARK_III.inner_radius_mm)
    assert converged == pytest.approx(3.8148472001e-8, rel=2e-11)

    # Reproduce the old finite-cutoff value without using it as production physics.
    half_width = well.half_width_mm
    d = well.door_width_mm
    fixed = 800.0 * (
        bertram_function(
            0.0,
            half_width + d,
            MARK_III.inner_radius_mm,
            settings=QuadratureSettings(1.485, 32_769),
        )
        - bertram_function(
            0.0,
            half_width,
            MARK_III.inner_radius_mm,
            settings=QuadratureSettings(1.485, 32_769),
        )
    )
    assert fixed == pytest.approx(-6.7268e-8, abs=1e-12)


def test_direct_four_term_thesis_integral_converges_to_complete_solution() -> None:
    well = well_geometry(TrapConfiguration(MARK_III, 8))
    points = np.asarray(
        [
            0.5 * (well.mirror_low_mm + well.mirror_high_mm),
            well.center_mm,
            0.5 * (well.door_low_mm + well.door_high_mm),
        ]
    )
    complete = np.asarray(trap_potential_v(0.0, points, well, MARK_III.inner_radius_mm))
    direct_4 = np.asarray(
        direct_trap_potential_v(
            0.0,
            points,
            well,
            MARK_III.inner_radius_mm,
            settings=QuadratureSettings(4.0, 32_769, 3),
        )
    )
    direct_8 = np.asarray(
        direct_trap_potential_v(
            0.0,
            points,
            well,
            MARK_III.inner_radius_mm,
            settings=QuadratureSettings(8.0, 65_537, 3),
        )
    )
    assert direct_4 == pytest.approx(complete, abs=5e-11)
    assert direct_8 == pytest.approx(complete, abs=5e-11)
    assert direct_4 == pytest.approx(direct_8, abs=5e-11)


def test_converged_bertram_matches_large_cutoff_direct_integral_away_from_wall() -> None:
    direct_settings = QuadratureSettings(k_max_per_mm=8.0, n_k=32_769)
    series_settings = BertramSeriesSettings(n_modes=1_024)
    z = np.asarray([-50.0, -5.0, 5.0, 50.0])
    for radius in (0.0, 3.0, 6.0, 9.0, 11.0):
        direct = bertram_function(radius, z, MARK_III.inner_radius_mm, settings=direct_settings)
        converged = converged_bertram_function(
            radius, z, MARK_III.inner_radius_mm, settings=series_settings
        )
        assert np.max(np.abs(np.asarray(direct) - np.asarray(converged))) < 2e-8


def test_interactive_direct_quadrature_matches_high_resolution_reference() -> None:
    from bl2_trap.electrostatic import bertram_function

    interactive_settings = QuadratureSettings(k_max_per_mm=1.485, n_k=4_097)
    reference_settings = QuadratureSettings(k_max_per_mm=1.485, n_k=32_769)
    for radius in (0.0, 3.0, 6.0, 9.0, 11.0):
        z = np.asarray([-200.0, -50.0, -5.0, 5.0, 50.0, 200.0])
        reference = bertram_function(
            radius, z, MARK_III.inner_radius_mm, settings=reference_settings
        )
        interactive = bertram_function(
            radius, z, MARK_III.inner_radius_mm, settings=interactive_settings
        )
        assert np.max(np.abs(np.asarray(reference) - np.asarray(interactive))) < 2e-8


def test_direct_potential_grid_is_finite_and_records_integral_settings() -> None:
    from bl2_trap.electrostatic import ElectrostaticPotential

    well = well_geometry(TrapConfiguration(MARK_III, 2))
    direct = ElectrostaticPotential.build(
        well,
        MARK_III.inner_radius_mm,
        radius_step_mm=3.0,
        z_step_mm=10.0,
        max_radius_mm=9.0,
        settings=BertramSeriesSettings(n_modes=1_024),
    )
    assert np.all(np.isfinite(direct.potential_grid_v))
    assert direct.metadata["method"] == "literal_bertram_verified_residue_acceleration"
    assert direct.metadata["bertram_series_modes"] == 1_024
    assert direct.metadata["direct_quadrature_selection"] == (
        "automatic_successive_k_max_convergence"
    )
    assert direct.metadata["bessel_ratio_evaluation"] == "scipy.special.i0_direct_ratio"
    assert direct.metadata["direct_vs_accelerated_max_abs_difference_v"] < 1.0e-7
    assert direct.metadata["no_potential_clipping_or_zero_forcing"] is True


def test_direct_backend_builds_requested_global_z_grid() -> None:
    configuration = TrapConfiguration(MARK_III, 2)
    well = well_geometry(configuration)
    potential = ElectrostaticPotential.build(
        well,
        MARK_III.inner_radius_mm,
        radius_step_mm=2.0,
        z_step_mm=10.0,
        max_radius_mm=10.0,
        settings=BertramSeriesSettings(n_modes=1_024),
    )
    assert potential.potential_grid_v.shape == (6, 41)
    assert np.all(np.isfinite(potential.potential_grid_v))


def test_direct_grid_never_overshoots_a_nonintegral_radius_limit() -> None:
    well = well_geometry(TrapConfiguration(MARK_III, 2))
    potential = ElectrostaticPotential.build(
        well,
        MARK_III.inner_radius_mm,
        radius_step_mm=0.5,
        z_step_mm=7.0,
        max_radius_mm=12.69,
        settings=BertramSeriesSettings(n_modes=1_024),
    )
    assert potential.radius_mm[-1] == pytest.approx(12.69)
    assert np.all(potential.radius_mm <= 12.69)
    assert potential.z_mm[-1] == pytest.approx(400.0)


def test_long_well_grid_obeys_laplace_maximum_principle() -> None:
    well = well_geometry(TrapConfiguration(MARK_III, 8))
    potential = ElectrostaticPotential.build(
        well,
        MARK_III.inner_radius_mm,
        radius_step_mm=1.0,
        z_step_mm=1.0,
        max_radius_mm=12.69,
    )
    assert np.min(potential.potential_grid_v) >= 0.0
    assert np.max(potential.potential_grid_v) <= MARK_III.applied_voltage_v
