from __future__ import annotations

import pytest

from bl2_trap.geometry import (
    MARK_II,
    MARK_II_MEASURED_ELECTRODE_LENGTHS_MM,
    MARK_II_MEASURED_SEPARATIONS_MM,
    MARK_III,
    electrode_groups,
    electrode_intervals,
    well_geometry,
)
from bl2_trap.models import DimensionSource, TrapConfiguration, TrapDefinition, TrapKind


def test_mark_iii_total_length_and_edges() -> None:
    assert MARK_III.kind.label == "Mark III"
    configuration = TrapConfiguration(MARK_III, 8)
    intervals = electrode_intervals(configuration)
    assert MARK_III.total_length_mm == pytest.approx(372.0)
    assert intervals[-1].low_mm == pytest.approx(25.4)
    assert intervals[0].high_mm == pytest.approx(397.4)


def test_mark_ii_total_length_and_edges() -> None:
    assert MARK_II.kind.label == "Mark II"
    configuration = TrapConfiguration(MARK_II, 10)
    intervals = electrode_intervals(configuration)
    assert MARK_II.total_length_mm == pytest.approx(342.6)
    assert intervals[-1].low_mm == pytest.approx(22.0)
    assert intervals[0].high_mm == pytest.approx(364.6)


def test_mark_iii_2_2_2_regions() -> None:
    well = well_geometry(TrapConfiguration(MARK_III, 2))
    assert well.door_low_mm == pytest.approx(339.4)
    assert well.door_high_mm == pytest.approx(397.4)
    assert well.mirror_low_mm == pytest.approx(213.8)
    assert well.mirror_high_mm == pytest.approx(271.8)
    assert well.central_low_mm == pytest.approx(276.6)
    assert well.central_high_mm == pytest.approx(334.6)


def test_mark_ii_movable_door_matches_documented_slosh_geometry() -> None:
    configuration = TrapConfiguration(MARK_II, 3, door_start_electrode=8)
    well = well_geometry(configuration)
    groups = electrode_groups(configuration)
    assert groups.door == (8, 9, 10)
    assert groups.central == (11, 12, 13)
    assert groups.mirror == (14, 15, 16)
    assert groups.label == "8,9,10 | 11,12,13 | 14,15,16"
    assert well.mirror_low_mm == pytest.approx(22.0)
    assert well.mirror_high_mm == pytest.approx(83.8)
    assert well.door_low_mm == pytest.approx(151.6)
    assert well.door_high_mm == pytest.approx(213.4)
    assert well.central_low_mm == pytest.approx(86.8)
    assert well.central_high_mm == pytest.approx(148.6)


def test_documented_default_group_membership() -> None:
    mark_ii = electrode_groups(TrapConfiguration(MARK_II, 3))
    assert mark_ii.door == (1, 2, 3)
    assert mark_ii.central == (4, 5, 6)
    assert mark_ii.mirror == (7, 8, 9)
    mark_iii = electrode_groups(TrapConfiguration(MARK_III, 2))
    assert mark_iii.door == (1, 2)
    assert mark_iii.central == (3, 4)
    assert mark_iii.mirror == (5, 6)


def test_published_mark_ii_dimensions_and_equation_widths() -> None:
    configuration = TrapConfiguration(
        MARK_II,
        3,
        electrode_lengths_mm=MARK_II_MEASURED_ELECTRODE_LENGTHS_MM,
        separations_mm=MARK_II_MEASURED_SEPARATIONS_MM,
        dimension_source=DimensionSource.PUBLISHED_MEASURED,
    )
    well = well_geometry(configuration)
    assert len(MARK_II_MEASURED_ELECTRODE_LENGTHS_MM) == 16
    assert len(MARK_II_MEASURED_SEPARATIONS_MM) == 15
    assert well.door_width_mm == pytest.approx(61.730)
    assert well.mirror_width_mm == pytest.approx(61.642)
    assert 2.0 * well.half_width_mm == pytest.approx(67.887)
    assert electrode_intervals(configuration)[-1].low_mm == pytest.approx(22.0)


def test_invalid_configuration_is_rejected() -> None:
    with pytest.raises(ValueError):
        TrapConfiguration(MARK_III, 9)


def test_custom_geometry_edits_change_actual_well_boundaries() -> None:
    baseline = well_geometry(TrapConfiguration(MARK_II, 4))
    custom = TrapDefinition(
        kind=TrapKind.MARK_II,
        total_electrodes=18,
        door_electrodes=2,
        electrode_length_mm=20.0,
        separation_mm=2.0,
        inner_radius_mm=14.0,
        downstream_edge_mm=25.0,
        applied_voltage_v=650.0,
    )
    edited = well_geometry(TrapConfiguration(custom, 4, door_start_electrode=2))
    assert edited.center_mm != pytest.approx(baseline.center_mm)
    assert edited.door_width_mm == pytest.approx(42.0)
    assert edited.mirror_width_mm == pytest.approx(42.0)
    assert custom.applied_voltage_v == pytest.approx(650.0)
    assert custom.total_length_mm == pytest.approx(394.0)
