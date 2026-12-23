import numpy as np
import pytest

from bl2_trap.beam import divergence_angle, scale_radius_for_divergence
from bl2_trap.bfield import UniformMagneticField
from bl2_trap.constants import PHYSICAL_CONSTANTS as C
from bl2_trap.fast_simulation import initialize_batch
from bl2_trap.models import InitializationMode
from bl2_trap.source_rk4_batch import source_guiding_centers
from bl2_trap.trajectory import initialize_invariants


class Ground:
    def value_v(self, pts):
        return np.zeros(np.shape(pts)[:-1])


def test_axes_and_quadrants():
    v = np.array([[a, b, 1] for a in [-3.0, 0.0, 3.0] for b in [-4.0, 0.0, 4.0]]) * 1e4
    x = np.zeros_like(v)
    f = UniformMagneticField(4.57)
    expected = (
        np.column_stack((v[:, 1], -v[:, 0], np.zeros(len(v))))
        * 1e3
        * C.proton_mass_kg
        / (C.proton_charge_c * 4.57)
    )
    batch = initialize_batch(x, v, f, Ground(), InitializationMode.THESIS_LEGACY)
    scalar = [
        initialize_invariants(pos, vel, f, Ground()).guiding_center_mm
        for pos, vel in zip(x, v, strict=True)
    ]
    for got in (
        batch.guiding_center_mm,
        scalar,
        source_guiding_centers(x, v, np.full(len(v), 4.57)),
    ):
        np.testing.assert_allclose(got, expected, atol=1e-15)
    assert np.all(batch.valid)


def test_half_angle_reaches_second_plane():
    for r1, r2, length in [(3.31, 6.93, 1700.0), (1, 2, 1), (2, 2, 15)]:
        angle = divergence_angle(r1, r2, length)
        assert np.tan(angle) == pytest.approx((r2 - r1) / length, abs=1e-15)
        edge = scale_radius_for_divergence(
            np.array([r1]),
            np.array([0.0]),
            upstream_radius_mm=r1,
            divergence_angle_rad=angle,
            upstream_z_mm=length,
        )
        assert edge[0] == pytest.approx(r2, abs=1e-14)
    for invalid in [np.nan, 0, -1, np.inf]:
        with pytest.raises(ValueError):
            divergence_angle(1, 2, invalid)
