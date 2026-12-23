from __future__ import annotations

import numpy as np

from bl2_trap.bfield import UniformMagneticField
from bl2_trap.diagnostics import run_detailed_simulation
from bl2_trap.electrostatic import ElectrostaticPotential
from bl2_trap.geometry import MARK_II, well_geometry
from bl2_trap.models import SimulationSettings, TrajectoryMode, TrapConfiguration
from bl2_trap.simulation import SimulationContext
from bl2_trap.visualization3d import (
    animated_history_figure,
    animated_trap_scene_figure,
    field_line_bundle,
    trace_guiding_center_history,
    trap_scene_figure,
)


def _context():
    configuration = TrapConfiguration(MARK_II, central_electrodes=3)
    potential = ElectrostaticPotential.build(
        well_geometry(configuration),
        MARK_II.inner_radius_mm,
        radius_step_mm=1.0,
        z_step_mm=2.0,
        z_min_mm=0.0,
        z_max_mm=400.0,
        max_radius_mm=8.0,
    )
    field = UniformMagneticField(4.57)
    return configuration, field, potential


def test_detailed_simulation_retains_event_records():
    configuration, field, potential = _context()
    result = run_detailed_simulation(
        configuration,
        1,
        SimulationContext(field=field, potential=potential),
        SimulationSettings(
            n_vertices=40, seed=9, trajectory_mode=TrajectoryMode.EFFECTIVE_POTENTIAL
        ),
    )
    assert len(result.events) == 40
    assert result.summary.vertices == 40
    assert {"proton_id", "x_birth_mm", "kinetic_energy_ev", "status"}.issubset(
        result.events.columns
    )
    assert (
        result.summary.trapped
        + result.summary.escaped_upstream
        + result.summary.escaped_downstream
        + result.summary.invalid
        == 40
    )


def test_3d_field_and_guiding_center_figures_are_buildable():
    configuration, field, potential = _context()
    lines = field_line_bundle(field, grid_size=3, transverse_extent_mm=2.0, step_mm=10.0)
    assert lines
    # A low-energy proton born in the central region gives a stable trajectory diagnostic.
    birth = np.array([0.4, -0.3, well_geometry(configuration).center_mm])
    velocity = np.array([1.2e5, 0.7e5, 0.8e5])
    history = trace_guiding_center_history(
        birth,
        velocity,
        field,
        potential,
        configuration,
        max_steps=5000,
    )
    assert not history.data.empty
    assert {"x_mm", "y_mm", "z_mm", "KE_parallel_eV", "B_T"}.issubset(history.data.columns)
    scene = trap_scene_figure(
        configuration,
        field,
        potential,
        field_lines=lines,
        histories=[history],
        show_potential_volume=True,
    )
    animation = animated_history_figure(history, max_frames=20)
    scene_animation = animated_trap_scene_figure(
        configuration,
        field,
        potential,
        history,
        field_lines=lines,
        max_frames=20,
        frame_duration_ms=25,
    )
    assert len(scene.data) > 5
    assert any(getattr(trace, "type", "") == "isosurface" for trace in scene.data)
    assert len(animation.frames) > 0
    assert len(scene_animation.frames) > 0
    assert any(getattr(trace, "name", "") == "Current proton GC" for trace in scene_animation.data)
    assert any(getattr(trace, "name", "") == "Traversed GC path" for trace in scene_animation.data)
    assert scene_animation.layout.sliders
    assert scene_animation.layout.margin.t >= 150
    assert scene_animation.layout.legend.y > scene_animation.layout.updatemenus[0].y
    assert animation.layout.margin.t >= 100


def test_requirements_file_is_pycharm_safe():
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    lines = [line.strip() for line in (root / "requirements.txt").read_text().splitlines()]
    assert not any(line.startswith("-e") for line in lines)
    assert any(line.startswith("streamlit") for line in lines)
