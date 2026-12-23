"""Trap geometry, electrode indexing, and potential-well boundaries."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .models import DimensionSource, TrapConfiguration, TrapDefinition, TrapKind

MARK_II = TrapDefinition(
    kind=TrapKind.MARK_II,
    total_electrodes=16,
    door_electrodes=3,
    electrode_length_mm=18.6,
    separation_mm=3.0,
    inner_radius_mm=13.0,
    downstream_edge_mm=22.0,
)

MARK_III = TrapDefinition(
    kind=TrapKind.MARK_III,
    total_electrodes=12,
    door_electrodes=2,
    electrode_length_mm=26.6,
    separation_mm=4.8,
    inner_radius_mm=12.7,
    downstream_edge_mm=25.4,
)

# Published Mark II dimensions from Table I of J. S. Nico et al.,
# Phys. Rev. C 71, 055502 (2005), arXiv:nucl-ex/0411041.
# Spacer i is the spacer immediately after electrode i in the upstream-to-
# downstream electrode numbering used by the experiment.
MARK_II_MEASURED_ELECTRODE_LENGTHS_MM = (
    18.600,
    18.479,
    18.646,
    18.591,
    18.759,
    18.573,
    18.481,
    18.550,
    18.600,
    18.599,
    18.576,
    18.562,
    18.593,
    18.558,
    18.586,
    18.600,
)

MARK_II_MEASURED_SEPARATIONS_MM = (
    3.000,
    3.005,
    2.951,
    3.014,
    2.997,
    3.002,
    3.008,
    3.003,
    3.019,
    3.002,
    3.001,
    2.998,
    3.005,
    2.929,
    3.002,
)


def nominal_dimension_arrays(
    definition: TrapDefinition,
) -> tuple[tuple[float, ...], tuple[float, ...]]:
    """Return explicit per-electrode and per-spacer nominal arrays."""
    return (
        (definition.electrode_length_mm,) * definition.total_electrodes,
        (definition.separation_mm,) * (definition.total_electrodes - 1),
    )


def default_dimension_arrays(
    definition: TrapDefinition, source: DimensionSource
) -> tuple[tuple[float, ...], tuple[float, ...]]:
    """Return the documented defaults for a requested dimension source.

    Mark II has a published measured table. Mark III measured dimensions remain
    unavailable, so its editable user-supplied table starts from nominal values
    without presenting those placeholders as experimental measurements.
    """
    if source is DimensionSource.PUBLISHED_MEASURED:
        if definition.kind is not TrapKind.MARK_II:
            raise ValueError("published individual dimensions are available only for Mark II")
        return MARK_II_MEASURED_ELECTRODE_LENGTHS_MM, MARK_II_MEASURED_SEPARATIONS_MM
    return nominal_dimension_arrays(definition)


@dataclass(frozen=True, slots=True)
class ElectrodeInterval:
    index: int
    low_mm: float
    high_mm: float

    @property
    def length_mm(self) -> float:
        return self.high_mm - self.low_mm


@dataclass(frozen=True, slots=True)
class WellGeometry:
    mirror_low_mm: float
    mirror_high_mm: float
    door_low_mm: float
    door_high_mm: float
    center_mm: float
    half_width_mm: float
    mirror_width_mm: float
    door_width_mm: float
    central_low_mm: float
    central_high_mm: float


@dataclass(frozen=True, slots=True)
class ElectrodeGroups:
    """Exact electrode membership for one trap configuration."""

    door: tuple[int, ...]
    central: tuple[int, ...]
    mirror: tuple[int, ...]

    @property
    def label(self) -> str:
        def group(values: tuple[int, ...]) -> str:
            return ",".join(str(value) for value in values)

        return f"{group(self.door)} | {group(self.central)} | {group(self.mirror)}"


def electrode_groups(configuration: TrapConfiguration) -> ElectrodeGroups:
    """Return the door, central, and mirror electrode numbers.

    Keeping this calculation in the geometry layer prevents result tables and
    scan labels from reconstructing electrode membership independently.
    """
    count = configuration.definition.door_electrodes
    door = tuple(
        range(configuration.door_start_electrode, configuration.door_start_electrode + count)
    )
    central_start = configuration.door_start_electrode + count
    central = tuple(range(central_start, central_start + configuration.central_electrodes))
    mirror_start = central_start + configuration.central_electrodes
    mirror = tuple(range(mirror_start, mirror_start + count))
    return ElectrodeGroups(door=door, central=central, mirror=mirror)


def _length_arrays(configuration: TrapConfiguration) -> tuple[np.ndarray, np.ndarray]:
    definition = configuration.definition
    lengths = np.asarray(
        configuration.electrode_lengths_mm
        if configuration.electrode_lengths_mm is not None
        else [definition.electrode_length_mm] * definition.total_electrodes,
        dtype=float,
    )
    separations = np.asarray(
        configuration.separations_mm
        if configuration.separations_mm is not None
        else [definition.separation_mm] * (definition.total_electrodes - 1),
        dtype=float,
    )
    if np.any(lengths <= 0) or np.any(separations < 0):
        raise ValueError("electrode lengths must be positive and separations non-negative")
    return lengths, separations


def electrode_intervals(configuration: TrapConfiguration) -> list[ElectrodeInterval]:
    """Return global-z electrode intervals ordered by electrode number.

    BL2 electrode numbering runs from upstream (1) to downstream (N), whereas z
    increases from downstream toward upstream in the magnetic-field coordinate system.
    """
    definition = configuration.definition
    lengths, separations = _length_arrays(configuration)
    # The measured reference is the low-z face of the last electrode.
    # Walk upstream from that face so the reference never drifts by rounding.
    low = float(definition.downstream_edge_mm)
    intervals: list[ElectrodeInterval] = []
    for i in range(len(lengths) - 1, -1, -1):
        high = low + float(lengths[i])
        intervals.append(ElectrodeInterval(i + 1, low, high))
        if i:
            low = high + float(separations[i - 1])
    intervals.reverse()
    expected_low = definition.downstream_edge_mm
    if not np.isclose(intervals[-1].low_mm, expected_low, atol=1e-9):
        raise RuntimeError("geometry construction failed to reproduce the downstream edge")
    return intervals


def well_geometry(configuration: TrapConfiguration) -> WellGeometry:
    intervals = electrode_intervals(configuration)
    groups = electrode_groups(configuration)

    door = [intervals[i - 1] for i in groups.door]
    central = [intervals[i - 1] for i in groups.central]
    mirror = [intervals[i - 1] for i in groups.mirror]

    door_low = min(x.low_mm for x in door)
    door_high = max(x.high_mm for x in door)
    mirror_low = min(x.low_mm for x in mirror)
    mirror_high = max(x.high_mm for x in mirror)
    if not mirror_high < door_low:
        raise RuntimeError("mirror must lie downstream of the door")

    center = 0.5 * (mirror_high + door_low)
    half_width = 0.5 * (door_low - mirror_high)
    return WellGeometry(
        mirror_low_mm=mirror_low,
        mirror_high_mm=mirror_high,
        door_low_mm=door_low,
        door_high_mm=door_high,
        center_mm=center,
        half_width_mm=half_width,
        mirror_width_mm=mirror_high - mirror_low,
        door_width_mm=door_high - door_low,
        central_low_mm=min(x.low_mm for x in central),
        central_high_mm=max(x.high_mm for x in central),
    )


def trap_definition(kind: TrapKind | str) -> TrapDefinition:
    kind = TrapKind(kind)
    return MARK_II if kind is TrapKind.MARK_II else MARK_III
