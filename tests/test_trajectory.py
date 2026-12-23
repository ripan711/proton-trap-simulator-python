from __future__ import annotations

import numpy as np
import pytest

from bl2_trap.bfield import UniformMagneticField
from bl2_trap.trajectory import TrajectoryStatus, classify_effective_potential


class SquareWellPotential:
    def value_v(self, xyz_mm: np.ndarray) -> float:
        z = float(np.asarray(xyz_mm)[2])
        return 800.0 if z <= 100.0 or z >= 300.0 else 0.0


class ZeroPotential:
    def value_v(self, xyz_mm: np.ndarray) -> float:
        return 0.0


class ShiftedSquareWellPotential:
    def __init__(self, offset_v: float) -> None:
        self.offset_v = float(offset_v)

    def value_v(self, xyz_mm: np.ndarray) -> float:
        return SquareWellPotential().value_v(xyz_mm) + self.offset_v


def test_central_low_energy_proton_is_trapped_by_two_barriers() -> None:
    result = classify_effective_potential(
        np.array([0.0, 0.0, 200.0]),
        np.array([0.0, 0.0, 100_000.0]),
        UniformMagneticField(4.57),
        SquareWellPotential(),
        step_mm=1.0,
    )
    assert result.status is TrajectoryStatus.TRAPPED
    assert result.upstream_barrier and result.downstream_barrier


def test_no_potential_barrier_allows_escape() -> None:
    result = classify_effective_potential(
        np.array([0.0, 0.0, 200.0]),
        np.array([0.0, 0.0, 100_000.0]),
        UniformMagneticField(4.57),
        ZeroPotential(),
        step_mm=2.0,
    )
    assert result.status is TrajectoryStatus.ESCAPED_UPSTREAM
    assert not result.upstream_barrier
    assert not result.downstream_barrier


def test_constant_potential_reference_shift_does_not_change_trapping() -> None:
    position = np.array([0.0, 0.0, 200.0])
    velocity = np.array([0.0, 0.0, 100_000.0])
    field = UniformMagneticField(4.57)
    baseline = classify_effective_potential(
        position, velocity, field, SquareWellPotential(), step_mm=1.0
    )
    shifted = classify_effective_potential(
        position, velocity, field, ShiftedSquareWellPotential(37.5), step_mm=1.0
    )
    assert shifted.status is baseline.status
    assert shifted.upstream_barrier is baseline.upstream_barrier
    assert shifted.downstream_barrier is baseline.downstream_barrier


def test_thesis_initialization_keeps_guiding_center_z_and_uses_field_at_gc() -> None:
    from bl2_trap.constants import PHYSICAL_CONSTANTS
    from bl2_trap.models import InitializationMode
    from bl2_trap.trajectory import initialize_invariants

    class YDependentField:
        def vector_t(self, xyz_mm: np.ndarray) -> np.ndarray:
            point = np.asarray(xyz_mm, dtype=float)
            scalar = point.ndim == 1
            point = np.atleast_2d(point)
            result = np.zeros_like(point)
            result[:, 2] = 4.5 + 0.001 * point[:, 1]
            return result[0] if scalar else result

        def magnitude_t(self, xyz_mm: np.ndarray) -> np.ndarray | float:
            value = np.linalg.norm(self.vector_t(xyz_mm), axis=-1)
            return float(value) if np.ndim(value) == 0 else value

    position = np.array([0.0, 0.0, 200.0])
    velocity = np.array([100_000.0, 0.0, 25_000.0])
    state = initialize_invariants(
        position,
        velocity,
        YDependentField(),
        ZeroPotential(),
        mode=InitializationMode.THESIS_LEGACY,
    )
    assert state.guiding_center_mm[2] == position[2]
    b_gc = float(YDependentField().magnitude_t(state.guiding_center_mm))
    transverse_ev = (
        0.5
        * PHYSICAL_CONSTANTS.proton_mass_kg
        * velocity[0] ** 2
        / PHYSICAL_CONSTANTS.proton_charge_c
    )
    assert state.magnetic_moment_ev_per_t == pytest.approx(transverse_ev / b_gc)


def test_batched_guiding_center_is_quadrant_safe_and_matches_scalar() -> None:
    from bl2_trap.source_rk4_batch import source_guiding_centers
    from bl2_trap.trajectory import initialize_invariants

    position = np.array([0.2, -0.3, 200.0])
    velocities = np.array(
        [
            [100_000.0, 100_000.0, 20_000.0],
            [-100_000.0, 100_000.0, 20_000.0],
            [-100_000.0, -100_000.0, 20_000.0],
            [100_000.0, -100_000.0, 20_000.0],
        ]
    )
    positions = np.repeat(position[None, :], len(velocities), axis=0)
    batched = source_guiding_centers(positions, velocities, np.full(4, 4.57))
    scalar = np.vstack(
        [
            initialize_invariants(
                position, velocity, UniformMagneticField(4.57), ZeroPotential()
            ).guiding_center_mm
            for velocity in velocities
        ]
    )
    assert batched == pytest.approx(scalar)


def test_legacy_time_step_classifier_handles_two_barriers() -> None:
    from bl2_trap.trajectory import classify_legacy_rk4

    result = classify_legacy_rk4(
        np.array([0.0, 0.0, 200.0]),
        np.array([0.0, 0.0, 100_000.0]),
        UniformMagneticField(4.57),
        SquareWellPotential(),
        max_steps=50_000,
    )
    assert result.status is TrajectoryStatus.TRAPPED
