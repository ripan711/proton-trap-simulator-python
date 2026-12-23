"""Definitions of the Monte Carlo cases described in the dissertation."""

from __future__ import annotations

from .models import BeamMode, FieldMode, LengthMode, MonteCarloCase, TrapKind

MARK_III_CASES: dict[int, MonteCarloCase] = {
    1: MonteCarloCase(
        1,
        FieldMode.UNIFORM,
        BeamMode.LINE,
        False,
        LengthMode.UNIFORM,
        "Uniform B, line beam, uniform electrode and separation lengths",
    ),
    2: MonteCarloCase(
        2,
        FieldMode.CALCULATED,
        BeamMode.LINE,
        False,
        LengthMode.UNIFORM,
        "Calculated B, line beam, uniform lengths",
    ),
    3: MonteCarloCase(
        3,
        FieldMode.CALCULATED,
        BeamMode.PROFILE,
        False,
        LengthMode.UNIFORM,
        "Calculated B, measured radial beam profile, nondivergent, uniform lengths",
    ),
    4: MonteCarloCase(
        4,
        FieldMode.CALCULATED,
        BeamMode.PROFILE,
        True,
        LengthMode.UNIFORM,
        "Calculated B, measured radial beam profile, divergent, uniform lengths",
    ),
    5: MonteCarloCase(
        5,
        FieldMode.CALCULATED,
        BeamMode.PROFILE,
        True,
        LengthMode.MEASURED,
        "Calculated B, divergent beam, user-supplied Mark III element dimensions",
    ),
    6: MonteCarloCase(
        6,
        FieldMode.UNIFORM,
        BeamMode.PROFILE,
        True,
        LengthMode.UNIFORM,
        "Uniform B, measured radial beam profile, divergent, uniform lengths",
    ),
}

MARK_II_CASES: dict[int, MonteCarloCase] = {
    1: MonteCarloCase(
        1,
        FieldMode.UNIFORM,
        BeamMode.LINE,
        False,
        LengthMode.UNIFORM,
        "Uniform B, line beam, uniform lengths",
    ),
    2: MonteCarloCase(
        2,
        FieldMode.UNIFORM,
        BeamMode.LINE,
        False,
        LengthMode.MEASURED,
        "Uniform B, line beam, measured lengths",
    ),
    3: MonteCarloCase(
        3,
        FieldMode.UNIFORM,
        BeamMode.PROFILE,
        False,
        LengthMode.MEASURED,
        "Uniform B, measured radial beam profile, nondivergent, measured lengths",
    ),
    4: MonteCarloCase(
        4,
        FieldMode.UNIFORM,
        BeamMode.PROFILE,
        True,
        LengthMode.MEASURED,
        "Uniform B, divergent beam, measured lengths",
    ),
    5: MonteCarloCase(
        5,
        FieldMode.CALCULATED,
        BeamMode.PROFILE,
        True,
        LengthMode.MEASURED,
        "Calculated B, divergent beam, measured lengths",
    ),
}


def get_case(trap_kind: TrapKind, case_id: int) -> MonteCarloCase:
    cases = MARK_II_CASES if trap_kind is TrapKind.MARK_II else MARK_III_CASES
    try:
        return cases[case_id]
    except KeyError as exc:
        raise ValueError(f"case {case_id} is not defined for {trap_kind.value}") from exc
