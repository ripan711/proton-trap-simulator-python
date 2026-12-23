import numpy as np
import pytest

from bl2_trap.electrostatic import (
    QuadratureSettings,
    converged_bertram_function,
    direct_trap_potential_v,
    trap_potential_v,
)
from bl2_trap.geometry import MARK_II, well_geometry
from bl2_trap.models import TrapConfiguration


@pytest.mark.parametrize("radius", [0.0, 4.0, 8.0, 11.5])
def test_face_and_neighbors(radius):
    well = well_geometry(TrapConfiguration(MARK_II, 5, 1))
    z = 130.0 + np.array([-0.02, -0.001, -1e-12, 0.0, 1e-12, 0.001, 0.02])
    expected = direct_trap_potential_v(
        radius, z, well, 13.0, settings=QuadratureSettings(24.0, 4801)
    )
    np.testing.assert_allclose(trap_potential_v(radius, z, well, 13.0), expected, atol=1e-8, rtol=0)
    vals = converged_bertram_function(radius, z - 130, 13.0)
    np.testing.assert_allclose(vals, -vals[::-1], atol=1e-12)
    assert np.all(np.diff(vals) > 0)
