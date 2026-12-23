import numpy as np
import pandas as pd
import pytest

from bl2_trap.analysis import correct_ratios, fit_lengths
from bl2_trap.beam import radial_profile, sample_radius_rejection
from bl2_trap.bfield import load_bfield_upload_rows
from bl2_trap.correction import correction_factor, paired_fraction_ratio_uncertainty
from bl2_trap.models import SimulationSettings


def table():
    return pd.DataFrame(
        dict(
            central_electrodes=[3, 4, 5, 6],
            ratio=[7.0, 9.0, 11.0, 13.0],
            sigma=0.2,
            correction_factor=1.05,
            correction_uncertainty=0.01,
        )
    )


def test_fit_and_reciprocal():
    t = table()
    data, f = fit_lengths(correct_ratios(t))
    assert data.corrected_sigma[0] == pytest.approx(np.hypot(0.21, 0.07))
    assert f.slope.tolist() == pytest.approx([2, 2.1])
    assert f.dof.tolist() == [2, 2]
    t.sigma /= t.ratio**2
    t.ratio = 1 / t.ratio
    inv, g = fit_lengths(correct_ratios(t, reciprocal=True))
    np.testing.assert_allclose(inv.corrected, 1 / data.corrected)
    np.testing.assert_allclose(f.slope, g.slope)
    np.testing.assert_allclose(f.sigma_slope, g.sigma_slope)


@pytest.mark.parametrize(
    "col,x",
    [
        ("central_electrodes", 4),
        ("sigma", 0),
        ("ratio", np.inf),
        ("correction_factor", 0),
        ("correction_uncertainty", -1),
    ],
)
def test_bad_inputs(col, x):
    t = table()
    t.loc[0, col] = x
    with pytest.raises(ValueError):
        correct_ratios(t)


def test_paired_covariance():
    a = np.array([1.0, 1, 0, 0, 1])
    b = np.array([0.0, 1, 0, 0, 1])
    assert paired_fraction_ratio_uncertainty(a, a) == 0
    cov = np.cov(a, b) / len(a)
    grad = np.array([1 / b.mean(), -a.mean() / b.mean() ** 2])
    assert paired_fraction_ratio_uncertainty(a, b) == pytest.approx(np.sqrt(grad @ cov @ grad))


def test_bad_counts_and_seed():
    with pytest.raises(ValueError):
        correction_factor(np.nan, 1, 1, 2)
    with pytest.raises(ValueError):
        correction_factor([1, 2], [3, 3], 1, 3)
    with pytest.raises(ValueError):
        SimulationSettings(seed=-1)
    with pytest.raises(ValueError):
        SimulationSettings(z_min_mm=np.nan)
    with pytest.raises(ValueError):
        load_bfield_upload_rows([("bad.txt", b"0 0 0 0 0 1\n0 0 0")])


def test_area_weighted_rejection():
    y, x = np.indices((91, 91))
    disk = ((x - 45) ** 2 + (y - 45) ** 2 < 30**2).astype(float)
    means = []
    for mode in ["legacy_intensity", "area_weighted"]:
        p = radial_profile(disk, pixel_size_mm=0.1, background=0, probability_convention=mode)
        means.append(sample_radius_rejection(p, 30000, np.random.default_rng(10)).mean())
    np.testing.assert_allclose(means, [1.5, 2], atol=0.04)
