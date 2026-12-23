"""Edge cases for a circular source in a finite Cartesian field."""

import json

import numpy as np
import pytest

from bl2_trap.beam import radial_profile, remove_planar_background, restrict_profile
from bl2_trap.bfield import MagneticField
from bl2_trap.cases import get_case
from bl2_trap.diagnostics import event_frame_from_source_batch
from bl2_trap.geometry import MARK_III, well_geometry
from bl2_trap.models import SimulationSettings, TrapConfiguration
from bl2_trap.simulation import SimulationContext, _slice_source_batch, field_coverage
from bl2_trap.source_rk4_batch import run_source_rk4_batch
from bl2_trap.visualization3d import trace_guiding_center_history


class Ground:
    def value_v(self, coords):
        return np.zeros(np.shape(coords)[:-1])


def tilted_field():
    # dx/dz = 1 lets us check the final partial step without a second integrator.
    axes = (np.array([-0.008, 0.008]), np.array([0.0, 0.008]), np.array([0.0, 0.4]))
    t = np.full((2, 2, 2), 4.0)
    return MagneticField(*axes, t, 0 * t, t)


def test_background_plane_and_signed_ring_average():
    y, x = np.mgrid[-20:21, -20:21]
    bg = 100 + 0.2 * x - 0.1 * y
    disk = np.where(x * x + y * y < 25, 500, 0)
    residual = 0.25 * x
    residual[:2, :] = 0
    residual[-2:, :] = 0
    corrected, fit, _ = remove_planar_background(
        bg + disk + residual, [(0, 41, 0, 2), (0, 41, 39, 41)]
    )
    np.testing.assert_allclose(bg, fit, atol=1e-11)
    for image, level in [(corrected, 0), (100 + disk + residual, 100)]:
        p = radial_profile(image, pixel_size_mm=0.2, centroid=(20.0, 20.0), background=level)
        np.testing.assert_allclose(p.intensity[p.radius_mm > 1.2], 0, atol=1e-10)
    with pytest.raises(ValueError, match="both image axes"):
        remove_planar_background(bg, [(0, 41, 0, 1)])


def test_boundary_time_and_field_stages():
    field = tilted_field()
    cfg = TrapConfiguration(MARK_III, 2, 1)
    # This z window is deliberately shorter than one RK step.
    x = np.array([[0.0, 0.0, 250.0], [7.9, 0.0, 250.0], [9.0, 0.0, 250.0], [7.99, 0.0, 250.0]])
    v = np.tile([0.0, 0.0, 1e5], (4, 1))
    v[3, 1] = 2e5
    b = run_source_rk4_batch(x, v, field, Ground(), well_geometry(cfg), z_max_mm=251.0)
    assert b.status.tolist() == ["escaped_upstream", "invalid", "invalid", "invalid"]
    assert b.field_exit_stage.tolist() == [0, 3, 1, 2]
    np.testing.assert_allclose(b.last_position_mm[:2], [[1, 0, 251], [7.9, 0, 250]])
    assert np.isnan(b.last_position_mm[2:]).all()
    assert b.max_abs_xy_mm[1] > 8.0
    h = trace_guiding_center_history(x[0], v[0], field, Ground(), cfg, z_max_mm=251.0)
    assert h.status == b.status[0]
    assert h.data.iloc[-1].time_s == pytest.approx(1e-8, abs=1e-15)
    np.testing.assert_allclose(
        h.data.iloc[-1][["x_mm", "y_mm", "z_mm"]].astype(float), b.last_position_mm[0]
    )
    frame = event_frame_from_source_batch(x[:2], v[:2], np.ones(2), _slice_source_batch(b, 2))
    assert frame.field_exit_stage.tolist() == [0, 3]
    assert frame.z_gc_last_mm.tolist() == [251.0, 250.0]


def test_all_unsupported_births_are_kept(monkeypatch):
    p = restrict_profile(radial_profile(np.ones((20, 20)), pixel_size_mm=1.0, background=0), 2.0)
    bad = []
    monkeypatch.setattr(
        "bl2_trap.simulation.sample_population",
        lambda *args: (np.tile([9.0, 0.0, 250.0], (3, 1)), np.ones((3, 3)), np.ones(3)),
    )
    result = field_coverage(
        get_case(MARK_III.kind, 4),
        SimulationContext(tilted_field(), Ground(), p),
        SimulationSettings(n_vertices=3),
        well_geometry(TrapConfiguration(MARK_III, 2, 1)),
        failures=bad,
    )
    assert result["field_failures"] == result["missing_last"] == result["births_outside_grid"] == 3
    assert result["centers_outside_grid"] == 0
    assert result["p_low"] == 0 and result["p_high"] == 1
    assert len(bad) == 3 and bad[0]["last_x_mm"] is None
    json.dumps(bad, allow_nan=False)
