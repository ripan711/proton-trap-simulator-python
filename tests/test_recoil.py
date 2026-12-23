from __future__ import annotations

import numpy as np
import pytest

from bl2_trap.numerics import trapezoid
from bl2_trap.recoil import (
    build_dissertation_recoil_spectrum,
    build_recoil_spectrum,
    sample_isotropic_velocity,
    sample_recoil_energy,
    sample_recoil_energy_rejection,
)


def test_recoil_spectrum_is_normalized_and_vanishes_at_endpoints() -> None:
    spectrum = build_recoil_spectrum(100_001)
    assert spectrum.endpoint_ev == pytest.approx(751.0)
    assert 350.0 < spectrum.peak_energy_ev < 390.0
    assert trapezoid(spectrum.pdf_per_ev, spectrum.energy_ev) == pytest.approx(1.0, abs=1e-10)
    assert spectrum.pdf_per_ev[0] == pytest.approx(0.0)
    assert spectrum.pdf_per_ev[-1] < 1e-15
    mean = trapezoid(spectrum.energy_ev * spectrum.pdf_per_ev, spectrum.energy_ev)
    assert mean == pytest.approx(357.0, abs=1.0)


def test_sampling_is_reproducible_and_isotropic() -> None:
    spectrum = build_recoil_spectrum()
    rng1 = np.random.default_rng(711)
    rng2 = np.random.default_rng(711)
    e1 = sample_recoil_energy(50_000, rng1, spectrum)
    e2 = sample_recoil_energy(50_000, rng2, spectrum)
    assert np.array_equal(e1, e2)
    velocities = sample_isotropic_velocity(e1, np.random.default_rng(12))
    directions = velocities / np.linalg.norm(velocities, axis=1)[:, None]
    assert np.mean(directions[:, 0]) == pytest.approx(0.0, abs=0.01)
    assert np.mean(directions[:, 1]) == pytest.approx(0.0, abs=0.01)
    assert np.mean(directions[:, 2]) == pytest.approx(0.0, abs=0.01)


def test_discretized_recoil_endpoints_are_exactly_zero() -> None:
    spectrum = build_recoil_spectrum(5001)
    assert spectrum.pdf_per_ev[0] == 0.0
    assert spectrum.pdf_per_ev[-1] == 0.0


def test_dissertation_recoil_grid_and_von_neumann_sampler() -> None:
    spectrum = build_dissertation_recoil_spectrum(75_101)
    assert spectrum.energy_ev[0] == 0.0
    assert spectrum.energy_ev[-1] == 751.0
    assert spectrum.pdf_per_ev[0] == 0.0
    assert spectrum.pdf_per_ev[-1] == 0.0
    assert trapezoid(spectrum.pdf_per_ev, spectrum.energy_ev) == pytest.approx(1.0, abs=1e-10)

    first = sample_recoil_energy_rejection(50_000, np.random.default_rng(711), spectrum)
    second = sample_recoil_energy_rejection(50_000, np.random.default_rng(711), spectrum)
    assert np.array_equal(first, second)
    expected_mean = trapezoid(spectrum.energy_ev * spectrum.pdf_per_ev, spectrum.energy_ev)
    assert np.mean(first) == pytest.approx(expected_mean, abs=2.0)


def test_generic_and_named_production_spectrum_are_identical() -> None:
    generic = build_recoil_spectrum(20_001)
    named = build_dissertation_recoil_spectrum(20_001)
    assert np.array_equal(generic.energy_ev, named.energy_ev)
    assert np.array_equal(generic.pdf_per_ev, named.pdf_per_ev)
    assert np.array_equal(generic.cdf, named.cdf)
