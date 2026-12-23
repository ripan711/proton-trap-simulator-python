"""Configuration, reference-data, and result I/O."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from .beam import radial_profile
from .geometry import trap_definition
from .models import (
    BeamProfile,
    DimensionSource,
    EventSamplingMode,
    InitializationMode,
    SimulationResult,
    SimulationSettings,
    SourceDomainMode,
    TrajectoryMode,
    TrapConfiguration,
    TrapKind,
)


def repository_root() -> Path:
    return Path(__file__).resolve().parents[2]


def load_yaml(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as stream:
        data = yaml.safe_load(stream)
    if not isinstance(data, dict):
        raise ValueError("configuration must be a YAML mapping")
    return data


def load_trap_configuration(path: str | Path) -> tuple[TrapConfiguration, int, SimulationSettings]:
    data = load_yaml(path)
    trap_data = data.get("trap", {})
    sim_data = data.get("simulation", {})
    for section, keys in [
        (trap_data, ["central_electrodes", "door_start_electrode"]),
        (sim_data, ["n_vertices", "seed", "max_field_steps"]),
        (data, ["case_id"]),
    ]:
        for key in keys:
            if key in section and type(section[key]) is not int:
                raise ValueError(f"{key} must be an integer")
    for key in ("allow_spatial_completion", "strict_source_quirks"):
        if key in sim_data and not isinstance(sim_data[key], bool):
            raise ValueError(f"{key} must be true or false")
    definition = trap_definition(TrapKind(trap_data["kind"]))
    configuration = TrapConfiguration(
        definition=definition,
        central_electrodes=int(trap_data["central_electrodes"]),
        door_start_electrode=int(trap_data.get("door_start_electrode", 1)),
        electrode_lengths_mm=(
            tuple(float(x) for x in trap_data["electrode_lengths_mm"])
            if "electrode_lengths_mm" in trap_data
            else None
        ),
        separations_mm=(
            tuple(float(x) for x in trap_data["separations_mm"])
            if "separations_mm" in trap_data
            else None
        ),
        dimension_source=DimensionSource(
            trap_data.get(
                "dimension_source",
                "user_supplied"
                if "electrode_lengths_mm" in trap_data or "separations_mm" in trap_data
                else "nominal",
            )
        ),
    )
    settings = SimulationSettings(
        n_vertices=int(sim_data.get("n_vertices", 10_000)),
        seed=int(sim_data.get("seed", 711)),
        trajectory_mode=TrajectoryMode(sim_data.get("trajectory_mode", "chapter5_rk4")),
        event_sampling_mode=EventSamplingMode(
            sim_data.get("event_sampling_mode", "thesis_validated")
        ),
        source_domain_mode=SourceDomainMode(sim_data.get("source_domain_mode", "strict")),
        initialization_mode=InitializationMode(
            sim_data.get("initialization_mode", "thesis_legacy")
        ),
        z_min_mm=float(sim_data.get("z_min_mm", 0.0)),
        z_max_mm=float(sim_data.get("z_max_mm", 400.0)),
        divergence_angle_rad=float(sim_data.get("divergence_angle_rad", 0.0021)),
        upstream_radius_mm=float(sim_data.get("upstream_radius_mm", 3.31)),
        reference_z_upstream_mm=float(sim_data.get("reference_z_upstream_mm", 400.0)),
        field_line_step_mm=float(sim_data.get("field_line_step_mm", 0.2)),
        max_field_steps=int(sim_data.get("max_field_steps", 100_000)),
        time_step_cyclotron_multiplier=float(sim_data.get("time_step_cyclotron_multiplier", 5.0)),
        allow_spatial_completion=bool(sim_data.get("allow_spatial_completion", False)),
        strict_source_quirks=bool(sim_data.get("strict_source_quirks", False)),
    )
    return configuration, int(data.get("case_id", 1)), settings


def load_npy_beam_profile(
    path: str | Path,
    *,
    pixel_size_mm: float,
    probability_convention: str = "legacy_intensity",
    background: float | None = None,
) -> BeamProfile:
    image = np.load(path)
    return radial_profile(
        image,
        pixel_size_mm=pixel_size_mm,
        probability_convention=probability_convention,  # type: ignore[arg-type]
        background=background,
        source=str(path),
    )


def save_result(result: SimulationResult, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result.as_dict(), indent=2, sort_keys=True), encoding="utf-8")
