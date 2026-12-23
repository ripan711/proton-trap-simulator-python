"""Load thesis-derived reference tables and verify reported correction factors."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .correction import correction_factor, poisson_count_ratio_uncertainty


def reference_root() -> Path:
    packaged = Path(__file__).resolve().parent / "resources" / "reference_tables"
    if packaged.exists():
        return packaged
    return Path(__file__).resolve().parents[2] / "data" / "reference_tables"


def reference_tables_available() -> bool:
    """Return whether the private numerical validation tables are installed."""
    base = reference_root()
    return (base / "mark_ii_outcomes.csv").is_file() and (base / "mark_iii_outcomes.csv").is_file()


def load_outcomes(trap: str, root: str | Path | None = None) -> pd.DataFrame:
    base = Path(root) if root is not None else reference_root()
    name = (
        "mark_ii_outcomes.csv"
        if trap.lower() in {"mark_ii", "ii", "2"}
        else "mark_iii_outcomes.csv"
    )
    return pd.read_csv(base / name)


def load_slosh_outcomes(trap: str, root: str | Path | None = None) -> pd.DataFrame:
    """Load the trap-position scans printed in dissertation Tables 7.3 and 7.4."""
    base = Path(root) if root is not None else reference_root()
    name = (
        "mark_ii_slosh_scan.csv"
        if trap.lower() in {"mark_ii", "ii", "2"}
        else "mark_iii_slosh_scan.csv"
    )
    frame = pd.read_csv(base / name).rename(
        columns={
            "starting_door_electrode": "door_start_electrode",
            "configuration": "electrode_groups",
        }
    )
    frame.insert(
        1,
        "trap_configuration",
        "3-3-3" if trap.lower() in {"mark_ii", "ii", "2"} else "2-2-2",
    )
    frame["percent_trapped"] = 100.0 * frame["trapped"] / frame["vertices_needed"]
    frame["source_table"] = (
        "Dissertation Table 7.3"
        if trap.lower() in {"mark_ii", "ii", "2"}
        else "Dissertation Table 7.4"
    )
    return frame


def load_reported_corrections(trap: str, root: str | Path | None = None) -> pd.DataFrame:
    base = Path(root) if root is not None else reference_root()
    name = (
        "mark_ii_correction_factors.csv"
        if trap.lower() in {"mark_ii", "ii", "2"}
        else "mark_iii_correction_factors.csv"
    )
    return pd.read_csv(base / name)


def load_nico_2005_mark_ii_corrections(root: str | Path | None = None) -> pd.DataFrame:
    """Load the BL1 Mark II factors printed in Nico et al. Table VIII.

    These values are an external historical cross-check, not the BL2 validation
    target: the article used a measured axial field expansion and its own beam
    geometry, whereas the dissertation uses the calculated three-dimensional BL2
    field and updated beam model.
    """
    base = Path(root) if root is not None else reference_root()
    return pd.read_csv(base / "nico_2005_mark_ii_correction_factors.csv")


def compare_mark_ii_with_nico_2005(root: str | Path | None = None) -> pd.DataFrame:
    """Compare recomputed dissertation BL2 factors with Nico's reported BL1 factors."""
    recomputed = recompute_corrections("mark_ii", root)
    nico = load_nico_2005_mark_ii_corrections(root).rename(
        columns={
            "correction_factor": "nico_2005_correction_factor",
            "statistical_uncertainty": "nico_2005_uncertainty",
            "source_table": "nico_source_table",
        }
    )
    result = recomputed.merge(nico, on="central_electrodes", validate="one_to_one")
    result["bl2_minus_nico"] = (
        result["recomputed_correction_factor"] - result["nico_2005_correction_factor"]
    )
    return result


def recompute_corrections(trap: str, root: str | Path | None = None) -> pd.DataFrame:
    frame = load_outcomes(trap, root)
    ideal = frame[frame["case_id"] == 1].sort_values("central_electrodes")
    realistic_case = 5 if trap.lower() in {"mark_ii", "ii", "2"} else 4
    realistic = frame[frame["case_id"] == realistic_case].sort_values("central_electrodes")
    if not np.array_equal(
        ideal["central_electrodes"].to_numpy(), realistic["central_electrodes"].to_numpy()
    ):
        raise ValueError("reference cases use different trap lengths")
    ideal_trapped = ideal["trapped"].to_numpy()
    ideal_vertices = ideal["vertices_needed"].to_numpy()
    realistic_trapped = realistic["trapped"].to_numpy()
    realistic_vertices = realistic["vertices_needed"].to_numpy()
    factors = correction_factor(
        ideal_trapped, ideal_vertices, realistic_trapped, realistic_vertices
    )
    uncertainties = poisson_count_ratio_uncertainty(
        ideal_trapped, ideal_vertices, realistic_trapped, realistic_vertices
    )
    return pd.DataFrame(
        {
            "central_electrodes": ideal["central_electrodes"].to_numpy(),
            "recomputed_correction_factor": factors,
            "recomputed_uncertainty": uncertainties,
            "ideal_case": 1,
            "realistic_case": realistic_case,
        }
    )


def validate_reported_corrections(trap: str, root: str | Path | None = None) -> pd.DataFrame:
    recomputed = recompute_corrections(trap, root)
    reported = load_reported_corrections(trap, root)
    merged = reported.merge(recomputed, on="central_electrodes", validate="one_to_one")
    merged["absolute_difference"] = np.abs(
        merged["correction_factor"] - merged["recomputed_correction_factor"]
    )
    if "statistical_uncertainty" in merged.columns:
        merged["uncertainty_absolute_difference"] = np.abs(
            merged["statistical_uncertainty"] - merged["recomputed_uncertainty"]
        )
    return merged
