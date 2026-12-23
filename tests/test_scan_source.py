"""Geometry, upstream source and field-boundary checks."""

from pathlib import Path

import numpy as np
import pytest

from bl2_trap.beam import (
    radial_profile,
    restrict_profile,
    sample_radius,
    sample_radius_rejection,
    scale_radius_for_divergence,
)
from bl2_trap.bfield import MagneticField
from bl2_trap.geometry import (
    MARK_II,
    MARK_III,
    default_dimension_arrays,
    electrode_groups,
    well_geometry,
)
from bl2_trap.models import DimensionSource, SimulationSettings, TrapConfiguration


@pytest.mark.parametrize("trap", [MARK_II, MARK_III])
def test_fixed_door_at_every_permitted_start(trap):
    d = trap.door_electrodes
    pitch = trap.electrode_length_mm + trap.separation_mm
    for start in range(1, trap.total_electrodes - 2 * d + 1):
        for n in range(1, trap.total_electrodes - 2 * d - start + 2):
            cfg = TrapConfiguration(trap, n, start)
            g = electrode_groups(cfg)
            w = well_geometry(cfg)
            assert g.door == tuple(range(start, start + d))
            assert g.mirror == tuple(range(start + d + n, start + 2 * d + n))
            low = trap.downstream_edge_mm + (trap.total_electrodes - start - d + 1) * pitch
            assert w.door_low_mm == pytest.approx(low)
            assert w.mirror_high_mm == pytest.approx(low - n * pitch - trap.separation_mm)
            assert w.center_mm == pytest.approx((w.door_low_mm + w.mirror_high_mm) / 2)


@pytest.mark.parametrize(
    "trap,n,last,expected",
    [(MARK_II, 3, 8, (22.0, 83.8, 151.6, 213.4)), (MARK_III, 2, 7, (25.4, 83.4, 151.0, 209.0))],
)
def test_translated_nominal_endpoints(trap, n, last, expected):
    w = well_geometry(TrapConfiguration(trap, n, last))
    assert (w.mirror_low_mm, w.mirror_high_mm, w.door_low_mm, w.door_high_mm) == pytest.approx(
        expected
    )


def test_measured_length_scan_uses_all_intervening_spacers():
    k = DimensionSource.PUBLISHED_MEASURED
    lengths, gaps = default_dimension_arrays(MARK_II, k)
    for n in range(3, 11):
        w = well_geometry(TrapConfiguration(MARK_II, n, 1, lengths, gaps, k))
        assert w.door_low_mm == pytest.approx(22 + sum(lengths[3:]) + sum(gaps[2:]))
        assert 2 * w.half_width_mm == pytest.approx(sum(lengths[3 : 3 + n]) + sum(gaps[2 : 3 + n]))
        assert w.mirror_width_mm == pytest.approx(
            sum(lengths[3 + n : 6 + n]) + sum(gaps[3 + n : 5 + n])
        )


def test_angle_changes_radius_from_fixed_upstream_plane():
    theta = 0.0021
    r = scale_radius_for_divergence(
        np.full(3, 3.31),
        np.array([400.0, 300.0, 0.0]),
        upstream_radius_mm=3.31,
        divergence_angle_rad=theta,
    )
    np.testing.assert_allclose(r, [3.31, 3.31 + 100 * np.tan(theta), 3.31 + 400 * np.tan(theta)])
    for invalid in [np.nan, -0.1, np.pi / 2]:
        with pytest.raises(ValueError):
            SimulationSettings(divergence_angle_rad=invalid)


def test_boundary_mode_cannot_extrapolate():
    path = Path(__file__).resolve().parents[1] / "data/public_demo/bfield"
    for enforce in [True, False]:
        f = MagneticField.from_directory(path, bounds_error=enforce)
        with pytest.raises(ValueError):
            f.vector_t([100.0, 0.0, 100.0])


def test_upstream_limit_accounts_for_mass_between_samples():
    p = radial_profile(np.ones((41, 41)), pixel_size_mm=1, background=0)
    assert restrict_profile(p, 0) is p
    r = restrict_profile(p, 4.4)
    assert r.excluded_probability == pytest.approx(1 - 4.4 / p.radius_mm[-1])
    assert r.radial_pdf.sum() == pytest.approx(1.0)
    assert r.radial_cdf[0] == 0 and r.radial_cdf[-1] == 1
    for fn in [sample_radius, sample_radius_rejection]:
        x = fn(r, 20000, np.random.default_rng(41))
        assert x.min() >= 0 and x.max() <= 4.4
        assert abs(x.mean() - 2.2) < 0.03
