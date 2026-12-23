from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from typer.testing import CliRunner

from bl2_trap.beam import radial_profile
from bl2_trap.cli import app
from bl2_trap.io import load_trap_configuration, save_result
from bl2_trap.models import SimulationResult, TrapKind
from bl2_trap.plotting import (
    beam_image_figure,
    correction_factor_figure,
    event_energy_histogram,
    event_radius_histogram,
    event_xy_density_figure,
    magnetic_axis_figure,
    potential_surface_figure,
    radial_profile_figure,
)
from bl2_trap.recoil import build_dissertation_recoil_spectrum

ROOT = Path(__file__).resolve().parents[1]


def test_yaml_configuration_and_result_round_trip(tmp_path: Path) -> None:
    configuration, case_id, settings = load_trap_configuration(
        ROOT / "examples" / "mark_iii_case1_ideal.yaml"
    )
    assert configuration.definition.kind is TrapKind.MARK_III
    assert configuration.central_electrodes == 2
    assert case_id == 1
    assert settings.seed == 711
    assert settings.source_domain_mode.value == "strict"
    assert settings.allow_spatial_completion is False

    result = SimulationResult(
        trap_kind=TrapKind.MARK_III,
        central_electrodes=2,
        case_id=1,
        seed=711,
        vertices=10,
        trapped=2,
        escaped_upstream=5,
        escaped_downstream=3,
        invalid=0,
        trapped_fraction=0.2,
        statistical_uncertainty=0.1,
        metadata={"backend": "test"},
    )
    path = tmp_path / "nested" / "result.json"
    save_result(result, path)
    payload = json.loads(path.read_text())
    assert payload["trap_kind"] == "mark_iii"
    assert payload["backend"] == "test"


def test_cli_reference_and_recoil_commands() -> None:
    from bl2_trap.reference import reference_tables_available

    runner = CliRunner()
    reference = runner.invoke(app, ["reference-summary"])
    assert reference.exit_code == 0
    expected = (
        "Mark III correction-factor validation"
        if reference_tables_available()
        else "Reference numerical tables are not included"
    )
    assert expected in reference.stdout
    recoil = runner.invoke(app, ["recoil-summary", "--points", "2001"])
    assert recoil.exit_code == 0
    assert "endpoint_eV" in recoil.stdout
    assert "751.0" in recoil.stdout
    assert "normalization" in recoil.stdout


def test_plotting_helpers_return_expected_figures() -> None:
    z = np.linspace(0.0, 400.0, 5)
    b = np.linspace(3.5, 4.6, 5)
    assert len(magnetic_axis_figure(z, b).data) == 1

    image = np.ones((21, 21))
    assert len(beam_image_figure(image, 0.2).data) == 1
    profile = radial_profile(image, pixel_size_mm=0.2, background=0.0)
    assert len(radial_profile_figure(profile).data) == 2

    frame = pd.DataFrame(
        {
            "central_electrodes": [2, 3],
            "correction_factor": [1.02, 1.01],
            "statistical_uncertainty": [0.001, 0.001],
        }
    )
    assert len(correction_factor_figure(frame, "Mark III").data) == 1
    assert len(potential_surface_figure(np.array([0.0, 1.0]), z, np.zeros((2, 5))).data) == 1


def test_source_diagnostic_plots_use_all_accumulated_vertices() -> None:
    events = pd.DataFrame(
        {
            "kinetic_energy_ev": [100.0, 200.0],
            "r_birth_mm": [0.0, 0.0],
            "x_birth_mm": [0.0, 0.0],
            "y_birth_mm": [0.0, 0.0],
        }
    )
    spectrum = build_dissertation_recoil_spectrum(2001)
    energy_edges = np.linspace(0.0, 751.0, 81)
    energy_counts = np.zeros(80)
    energy_counts[10] = 12345
    energy = event_energy_histogram(
        events,
        spectrum=spectrum,
        observed_edges_ev=energy_edges,
        observed_counts=energy_counts,
    )
    assert "12,345" in energy.data[0].name
    assert len(energy.data) == 2

    radius_edges = np.linspace(0.0, 13.0, 71)
    radius_counts = np.zeros(70)
    radius_counts[0] = 12345
    radius = event_radius_histogram(
        events,
        observed_edges_mm=radius_edges,
        observed_counts=radius_counts,
    )
    assert "12,345" in radius.data[0].name

    density = event_xy_density_figure(events)
    assert tuple(density.layout.xaxis.range) == (-0.5, 0.5)
    assert tuple(density.layout.yaxis.range) == (-0.5, 0.5)
