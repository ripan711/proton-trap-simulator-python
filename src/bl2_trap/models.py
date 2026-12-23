"""Typed configuration and result models."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path

import numpy as np


class TrapKind(StrEnum):
    MARK_II = "mark_ii"
    MARK_III = "mark_iii"

    @property
    def label(self) -> str:
        """Human-readable trap name with the Roman numeral preserved."""
        return "Mark II" if self is TrapKind.MARK_II else "Mark III"


class FieldMode(StrEnum):
    UNIFORM = "uniform"
    CALCULATED = "calculated"


class BeamMode(StrEnum):
    LINE = "line"
    PROFILE = "profile"


class LengthMode(StrEnum):
    UNIFORM = "uniform"
    MEASURED = "measured"


class DimensionSource(StrEnum):
    """Provenance of the per-element electrode and spacer dimensions."""

    NOMINAL = "nominal"
    PUBLISHED_MEASURED = "published_measured"
    USER_SUPPLIED = "user_supplied"

    @property
    def label(self) -> str:
        labels = {
            DimensionSource.NOMINAL: "Trap-specific nominal",
            DimensionSource.PUBLISHED_MEASURED: "Published Mark II measurement",
            DimensionSource.USER_SUPPLIED: "User supplied",
        }
        return labels[self]


class TrajectoryMode(StrEnum):
    EFFECTIVE_POTENTIAL = "effective_potential"
    LEGACY_RK4 = "legacy_rk4"
    CHAPTER5_RK4 = "chapter5_rk4"
    # Distinct forensic mode. It must not alias the corrected production route:
    # Enum aliases made ordinary Chapter 5 runs use historical source quirks.
    HISTORICAL_SOURCE_RK4 = "historical_source_rk4"


class EventSamplingMode(StrEnum):
    """Random event-generation convention independent of the trajectory engine."""

    THESIS_VALIDATED = "thesis_validated"
    HISTORICAL_SOURCE = "historical_source"


class SourceDomainMode(StrEnum):
    """Policy for sampled decay vertices outside a finite input domain."""

    STRICT = "strict"
    CONDITIONAL = "conditional"


class InitializationMode(StrEnum):
    """How the proton guiding-center invariants are initialized.

    ``THESIS_LEGACY`` is the stable configuration-file name for the Chapter 5
    axial-field initialization. It evaluates the printed coordinate equations in
    quadrant-safe vector form, keeps the guiding-center z coordinate unchanged,
    and evaluates the magnetic moment at the guiding-center point.
    ``LOCAL_FIELD_VECTOR`` is an internal three-dimensional sensitivity model.
    """

    THESIS_LEGACY = "thesis_legacy"
    LOCAL_FIELD_VECTOR = "local_field_vector"


@dataclass(frozen=True, slots=True)
class TrapDefinition:
    kind: TrapKind
    total_electrodes: int
    door_electrodes: int
    electrode_length_mm: float
    separation_mm: float
    inner_radius_mm: float
    downstream_edge_mm: float
    applied_voltage_v: float = 800.0

    def __post_init__(self) -> None:
        integer_fields = {
            "total_electrodes": self.total_electrodes,
            "door_electrodes": self.door_electrodes,
        }
        for name, value in integer_fields.items():
            if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value <= 0:
                raise ValueError(f"{name} must be positive")
        if self.total_electrodes < 2 * self.door_electrodes + 1:
            raise ValueError(
                "trap must contain two door regions and at least one central electrode"
            )
        positive_fields = {
            "electrode_length_mm": self.electrode_length_mm,
            "inner_radius_mm": self.inner_radius_mm,
        }
        for name, value in positive_fields.items():
            if not np.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")
        if not np.isfinite(self.separation_mm) or self.separation_mm < 0:
            raise ValueError("separation_mm must be finite and non-negative")
        if not np.isfinite(self.downstream_edge_mm):
            raise ValueError("downstream_edge_mm must be finite")
        if not np.isfinite(self.applied_voltage_v) or self.applied_voltage_v < 0:
            raise ValueError("applied_voltage_v must be finite and non-negative")

    @property
    def total_length_mm(self) -> float:
        return (
            self.total_electrodes * self.electrode_length_mm
            + (self.total_electrodes - 1) * self.separation_mm
        )


@dataclass(frozen=True, slots=True)
class TrapConfiguration:
    definition: TrapDefinition
    central_electrodes: int
    door_start_electrode: int = 1
    electrode_lengths_mm: tuple[float, ...] | None = None
    separations_mm: tuple[float, ...] | None = None
    dimension_source: DimensionSource = DimensionSource.NOMINAL

    def __post_init__(self) -> None:
        if any(
            isinstance(v, bool) or not isinstance(v, (int, np.integer))
            for v in (self.central_electrodes, self.door_start_electrode)
        ):
            raise ValueError("Electrode indices must be integers")
        d = self.definition.door_electrodes
        last_used = self.door_start_electrode + d + self.central_electrodes + d - 1
        if self.central_electrodes < 1:
            raise ValueError("central_electrodes must be positive")
        if self.door_start_electrode < 1 or last_used > self.definition.total_electrodes:
            raise ValueError("requested door/central/mirror region exceeds the trap")
        if (
            self.electrode_lengths_mm is not None
            and len(self.electrode_lengths_mm) != self.definition.total_electrodes
        ):
            raise ValueError("electrode_lengths_mm must contain one value per electrode")
        expected_separations = self.definition.total_electrodes - 1
        if self.separations_mm is not None and len(self.separations_mm) != expected_separations:
            raise ValueError("separations_mm must contain one value between each electrode")
        if self.electrode_lengths_mm is not None:
            values = np.asarray(self.electrode_lengths_mm, dtype=float)
            if not np.all(np.isfinite(values)) or np.any(values <= 0):
                raise ValueError("individual electrode lengths must be finite and positive")
        if self.separations_mm is not None:
            values = np.asarray(self.separations_mm, dtype=float)
            if not np.all(np.isfinite(values)) or np.any(values < 0):
                raise ValueError("individual separations must be finite and non-negative")
        if self.dimension_source is not DimensionSource.NOMINAL and (
            self.electrode_lengths_mm is None or self.separations_mm is None
        ):
            raise ValueError(
                "published or user-supplied dimensions require complete electrode and spacer arrays"
            )


@dataclass(frozen=True, slots=True)
class MonteCarloCase:
    case_id: int
    field_mode: FieldMode
    beam_mode: BeamMode
    divergent_beam: bool
    length_mode: LengthMode
    description: str


@dataclass(frozen=True, slots=True)
class BeamProfile:
    radius_mm: np.ndarray
    intensity: np.ndarray
    radial_pdf: np.ndarray
    radial_cdf: np.ndarray
    centroid_x_px: float
    centroid_y_px: float
    pixel_size_mm: float
    background: float
    probability_convention: str
    source: str = ""
    excluded_probability: float = 0.0


@dataclass(frozen=True, slots=True)
class SimulationSettings:
    n_vertices: int = 10_000
    seed: int = 711
    trajectory_mode: TrajectoryMode = TrajectoryMode.CHAPTER5_RK4
    event_sampling_mode: EventSamplingMode = EventSamplingMode.THESIS_VALIDATED
    source_domain_mode: SourceDomainMode = SourceDomainMode.STRICT
    initialization_mode: InitializationMode = InitializationMode.THESIS_LEGACY
    z_min_mm: float = 0.0
    z_max_mm: float = 400.0
    divergence_angle_rad: float = 0.0021
    upstream_radius_mm: float = 3.31
    reference_z_upstream_mm: float = 400.0
    field_line_step_mm: float = 0.2
    max_field_steps: int = 100_000
    time_step_cyclotron_multiplier: float = 5.0
    allow_spatial_completion: bool = False
    strict_source_quirks: bool = False

    def __post_init__(self) -> None:
        for count in (self.n_vertices, self.seed, self.max_field_steps):
            if isinstance(count, bool) or not isinstance(count, (int, np.integer)) or count < 0:
                raise ValueError("Counts and seed must be nonnegative integers")
        if not np.isfinite(
            [
                self.z_min_mm,
                self.z_max_mm,
                self.upstream_radius_mm,
                self.reference_z_upstream_mm,
                self.field_line_step_mm,
                self.time_step_cyclotron_multiplier,
            ]
        ).all():
            raise ValueError("Geometry and step settings must be finite")
        if self.n_vertices <= 0:
            raise ValueError("n_vertices must be positive")
        if not np.isfinite(self.seed):
            raise ValueError("seed must be finite")
        if self.z_max_mm <= self.z_min_mm:
            raise ValueError("z_max_mm must exceed z_min_mm")
        if self.upstream_radius_mm <= 0:
            raise ValueError("upstream_radius_mm must be positive")
        if self.field_line_step_mm <= 0:
            raise ValueError("field_line_step_mm must be positive")
        if self.max_field_steps <= 0:
            raise ValueError("max_field_steps must be positive")
        if self.time_step_cyclotron_multiplier <= 0:
            raise ValueError("time_step_cyclotron_multiplier must be positive")
        if not 0 <= self.divergence_angle_rad < np.pi / 2:
            raise ValueError("Divergence must be in [0, pi/2) radians")


@dataclass(slots=True)
class SimulationResult:
    trap_kind: TrapKind
    central_electrodes: int
    case_id: int
    seed: int
    vertices: int
    trapped: int
    escaped_upstream: int
    escaped_downstream: int
    invalid: int
    trapped_fraction: float
    statistical_uncertainty: float
    metadata: dict[str, object] = field(default_factory=dict)

    def as_dict(self) -> dict[str, object]:
        return {
            "trap_kind": self.trap_kind.value,
            "central_electrodes": self.central_electrodes,
            "case_id": self.case_id,
            "seed": self.seed,
            "vertices": self.vertices,
            "trapped": self.trapped,
            "escaped_upstream": self.escaped_upstream,
            "escaped_downstream": self.escaped_downstream,
            "invalid": self.invalid,
            "trapped_fraction": self.trapped_fraction,
            "statistical_uncertainty": self.statistical_uncertainty,
            **self.metadata,
        }


@dataclass(frozen=True, slots=True)
class DataPaths:
    root: Path

    @property
    def reference_tables(self) -> Path:
        return self.root / "data" / "reference_tables"

    @property
    def public_demo(self) -> Path:
        return self.root / "data" / "public_demo"

    @property
    def private_reference(self) -> Path:
        return self.root / "data" / "private_reference"
