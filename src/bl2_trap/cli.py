"""Command-line interface for audits, reference checks, and model preparation."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import typer
from rich.console import Console
from rich.table import Table

from .beam import analyze_beam_image, radial_profile
from .bfield import MagneticField, UniformMagneticField, audit_bfield_directory, field_tables
from .cases import get_case
from .diagnostics import run_detailed_simulation
from .electrostatic import ElectrostaticPotential
from .geometry import trap_definition, well_geometry
from .io import load_trap_configuration, save_result
from .models import (
    BeamMode,
    FieldMode,
    TrajectoryMode,
    TrapConfiguration,
    TrapKind,
)
from .numerics import trapezoid
from .recoil import (
    build_dissertation_recoil_spectrum,
)
from .reference import reference_tables_available, validate_reported_corrections
from .simulation import SimulationContext, configuration_for_case, run_until_trapped

app = typer.Typer(
    no_args_is_help=True, help="Segmented proton-trap simulation and validation tools"
)
console = Console()


@app.command("audit-bfield")
def audit_bfield(
    directory: Path = typer.Argument(..., exists=True, file_okay=False, readable=True),
    output: Path | None = typer.Option(None, "--output", "-o"),
) -> None:
    """Validate the magnetic-field text files and regular grid."""
    audit = audit_bfield_directory(directory)
    payload = audit.as_dict()
    console.print_json(json.dumps(payload))
    if output is not None:
        output.write_text(json.dumps(payload, indent=2), encoding="utf-8")


@app.command("reference-summary")
def reference_summary() -> None:
    """Show thesis-derived correction factors and arithmetic regression checks."""
    if not reference_tables_available():
        console.print(
            "Reference numerical tables are not included in this public build. "
            "Use generated simulation results or an authorized private validation package."
        )
        return
    for trap, label in (("mark_ii", "Mark II"), ("mark_iii", "Mark III")):
        frame = validate_reported_corrections(trap)
        table = Table(title=f"{label} correction-factor validation")
        for column in (
            "central_electrodes",
            "reported factor",
            "recomputed factor",
            "reported sigma",
            "recomputed sigma",
            "max |delta|",
        ):
            table.add_column(column)
        for row in frame.itertuples(index=False):
            table.add_row(
                str(row.central_electrodes),
                f"{row.correction_factor:.6f}",
                f"{row.recomputed_correction_factor:.9f}",
                f"{row.statistical_uncertainty:.6f}",
                f"{row.recomputed_uncertainty:.9f}",
                f"{max(row.absolute_difference, row.uncertainty_absolute_difference):.3e}",
            )
        console.print(table)


@app.command("recoil-summary")
def recoil_summary(points: int = typer.Option(20_001, min=1001)) -> None:
    """Print endpoint, peak, normalization, and mean of the recoil spectrum."""
    spectrum = build_dissertation_recoil_spectrum(points)
    mean = float(trapezoid(spectrum.energy_ev * spectrum.pdf_per_ev, spectrum.energy_ev))
    console.print(
        {
            "endpoint_eV": spectrum.endpoint_ev,
            "peak_eV": spectrum.peak_energy_ev,
            "mean_eV": mean,
            "normalization": float(trapezoid(spectrum.pdf_per_ev, spectrum.energy_ev)),
        }
    )


@app.command("beam-profile")
def beam_profile(
    image_path: Path = typer.Argument(..., exists=True, dir_okay=False),
    pixel_size_mm: float = typer.Option(..., min=1e-9),
    output: Path = typer.Option(Path("beam_profile.csv"), "--output", "-o"),
    convention: str = typer.Option("legacy_intensity"),
) -> None:
    """Build a radial profile from an NPY beam image."""
    image = np.load(image_path)
    profile = radial_profile(
        image,
        pixel_size_mm=pixel_size_mm,
        probability_convention=convention,  # type: ignore[arg-type]
        source=str(image_path),
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savetxt(
        output,
        np.column_stack(
            (profile.radius_mm, profile.intensity, profile.radial_pdf, profile.radial_cdf)
        ),
        delimiter=",",
        header="radius_mm,intensity,radial_pdf,radial_cdf",
        comments="",
    )
    console.print(f"Wrote {output}")


@app.command("analyze-beam-tiff")
def analyze_beam_tiff(
    image_path: Path = typer.Argument(..., exists=True, dir_okay=False),
    crop_x: float = typer.Option(..., help="Crop center x in full-image pixels"),
    crop_y: float = typer.Option(..., help="Crop center y in full-image pixels"),
    crop_half_width: int = typer.Option(50, min=10),
    pixel_size_mm: float = typer.Option(..., min=1e-9),
    intensity_transform: str = typer.Option(
        "raw", help="Use 'raw' for stored intensity/PSL; 'square' only for calibrated amplitudes"
    ),
    frame_index: int = typer.Option(
        0, min=0, help="Zero-based image page within a multi-page TIFF"
    ),
    convention: str = typer.Option("legacy_intensity"),
    output_prefix: Path = typer.Option(Path("outputs/beam_analysis"), "--output-prefix", "-o"),
) -> None:
    """Reproduce the TIFF crop/background/centroid/radial-profile workflow."""
    profile, analysis, corrected = analyze_beam_image(
        image_path,
        crop_center_xy=(crop_x, crop_y),
        crop_half_width_px=crop_half_width,
        pixel_size_mm=pixel_size_mm,
        intensity_transform=intensity_transform,  # type: ignore[arg-type]
        frame_index=frame_index,
        probability_convention=convention,  # type: ignore[arg-type]
    )
    output_prefix.parent.mkdir(parents=True, exist_ok=True)
    np.save(output_prefix.with_suffix(".npy"), corrected)
    np.savetxt(
        output_prefix.with_name(output_prefix.name + "_radial.csv"),
        np.column_stack(
            (profile.radius_mm, profile.intensity, profile.radial_pdf, profile.radial_cdf)
        ),
        delimiter=",",
        header="radius_mm,intensity,radial_pdf,radial_cdf",
        comments="",
    )
    output_prefix.with_name(output_prefix.name + "_metadata.json").write_text(
        json.dumps(analysis, indent=2, default=str), encoding="utf-8"
    )
    console.print_json(json.dumps(analysis, default=str))


@app.command("build-potential")
def build_potential(
    trap: TrapKind = typer.Option(TrapKind.MARK_III),
    central: int = typer.Option(2, min=1),
    output: Path = typer.Option(Path("potential.npz"), "--output", "-o"),
    radius_step_mm: float = typer.Option(0.5, min=0.05),
    z_step_mm: float = typer.Option(0.5, min=0.05),
) -> None:
    """Generate an automatically verified Bertram φ(r,z) cache."""
    definition = trap_definition(trap)
    configuration = TrapConfiguration(definition, central)
    well = well_geometry(configuration)
    potential = ElectrostaticPotential.build(
        well,
        definition.inner_radius_mm,
        voltage_v=definition.applied_voltage_v,
        radius_step_mm=radius_step_mm,
        z_step_mm=z_step_mm,
        max_radius_mm=min(12.0, definition.inner_radius_mm - 0.1),
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    potential.save(output, trap=trap.value, central_electrodes=central)
    console.print(f"Wrote {output} with shape {potential.potential_grid_v.shape}")


@app.command("field-axis")
def field_axis(
    directory: Path = typer.Argument(..., exists=True, file_okay=False),
    output: Path = typer.Option(Path("axis_field.csv"), "--output", "-o"),
) -> None:
    """Export the calculated magnetic-field magnitude on the bore axis."""
    field = MagneticField.from_directory(directory)
    z_mm, b_t = field.axis_profile()
    np.savetxt(output, np.column_stack((z_mm, b_t)), delimiter=",", header="z_mm,B_T", comments="")
    console.print(f"Wrote {output}")


@app.command("simulate")
def simulate(
    config: Path = typer.Argument(..., exists=True, dir_okay=False, readable=True),
    bfield: Path | None = typer.Option(
        None, help="Calculated B-field directory or combined text file"
    ),
    radius_limit_mm: float = typer.Option(
        0.0, min=0.0, help="Upstream radius limit in mm. Zero uses the full image."
    ),
    beam_npy: Path | None = typer.Option(None, help="Processed beam image/wave saved as NPY"),
    beam_background: str = typer.Option("plane", help="plane, median or none"),
    beam_pixel_mm: float = typer.Option(0.2, min=1e-6),
    beam_convention: str = typer.Option("legacy_intensity"),
    uniform_b_t: float = typer.Option(
        4.57,
        "--uniform-b-t",
        min=1e-6,
        help="Uniform axial field strength in tesla; the source 4.5749 T value is forced only in strict source-forensics mode.",
    ),
    potential_cache: Path | None = typer.Option(None, help="Load or save an NPZ potential cache"),
    output: Path = typer.Option(Path("outputs/simulation.json"), "--output", "-o"),
    target_trapped: int | None = typer.Option(None, min=1, help="Use fixed-trapped-count stopping"),
    radius_step_mm: float = typer.Option(0.5, min=0.05),
    z_step_mm: float = typer.Option(0.5, min=0.05),
    batch_size: int = typer.Option(10_000, min=1),
) -> None:
    """Run one configured trap/case with explicit local inputs.

    Missing calculated fields, beam profiles, or measured dimensions are errors;
    the command never substitutes nominal values silently.
    """
    configuration, case_id, settings = load_trap_configuration(config)
    if settings.trajectory_mode is not TrajectoryMode.CHAPTER5_RK4:
        raise typer.BadParameter(
            "normal simulation is locked to the Chapter 5 equal-time-step RK4 trajectory method"
        )
    case = get_case(configuration.definition.kind, case_id)

    configuration = configuration_for_case(configuration, case)
    if case.field_mode is FieldMode.UNIFORM:
        field = UniformMagneticField(uniform_b_t)
    else:
        if bfield is None:
            raise typer.BadParameter("this case requires --bfield")
        field = (
            MagneticField.from_directory(bfield)
            if bfield.is_dir()
            else MagneticField.from_file(bfield)
        )

    profile = None
    if case.beam_mode is BeamMode.PROFILE:
        if beam_npy is None:
            raise typer.BadParameter("this case requires --beam-npy")
        from .beam import estimate_background, remove_planar_background, restrict_profile

        image = np.load(beam_npy, allow_pickle=False)
        h, w = image.shape
        a, b = max(2, round(0.16 * w)), max(2, round(0.16 * h))
        if beam_background == "plane":
            regions = [(0, a, 0, h), (w - a, w, 0, h), (a, w - a, 0, b), (a, w - a, h - b, h)]
            image, _, _ = remove_planar_background(image, regions, clip_negative=False)
        elif beam_background == "median":
            image = image - estimate_background(image)
        elif beam_background != "none":
            raise typer.BadParameter("Choose plane, median or none")
        profile = radial_profile(
            image,
            pixel_size_mm=beam_pixel_mm,
            background=0.0,
            centroid_method="gaussian",
            probability_convention=beam_convention,  # type: ignore[arg-type]
            source=str(beam_npy),
            clip_negative=False,
        )
        profile = restrict_profile(profile, radius_limit_mm)

    well = well_geometry(configuration)
    potential: ElectrostaticPotential | None = None
    if potential_cache is not None and potential_cache.exists():
        candidate = ElectrostaticPotential.load(potential_cache)
        metadata = candidate.metadata

        def consistent(x, y):
            return np.isclose(x, y, rtol=1e-12, atol=1e-12)

        cache_matches = bool(
            candidate.z_mm[0] == settings.z_min_mm
            and candidate.z_mm[-1] == settings.z_max_mm
            and metadata.get("method") == "literal_bertram_verified_residue_acceleration"
            and consistent(
                float(metadata.get("voltage_v", np.nan)), configuration.definition.applied_voltage_v
            )
            and consistent(
                float(metadata.get("electrode_radius_mm", np.nan)),
                configuration.definition.inner_radius_mm,
            )
            and consistent(float(metadata.get("radius_step_mm", np.nan)), radius_step_mm)
            and consistent(float(metadata.get("z_step_mm", np.nan)), z_step_mm)
            and consistent(float(metadata.get("diagnostic_well_center_mm", np.nan)), well.center_mm)
            and consistent(
                float(metadata.get("diagnostic_central_width_mm", np.nan)),
                2.0 * well.half_width_mm,
            )
            and consistent(
                float(metadata.get("diagnostic_door_width_mm", np.nan)), well.door_width_mm
            )
            and consistent(
                float(metadata.get("diagnostic_mirror_width_mm", np.nan)), well.mirror_width_mm
            )
        )
        if cache_matches:
            potential = candidate
        else:
            console.print("Potential cache inputs changed; rebuilding the verified grid.")
    if potential is None:
        potential = ElectrostaticPotential.build(
            well,
            configuration.definition.inner_radius_mm,
            voltage_v=configuration.definition.applied_voltage_v,
            radius_step_mm=radius_step_mm,
            z_step_mm=z_step_mm,
            z_min_mm=settings.z_min_mm,
            z_max_mm=settings.z_max_mm,
            max_radius_mm=min(12.0, configuration.definition.inner_radius_mm - 0.1),
        )
        if potential_cache is not None:
            potential_cache.parent.mkdir(parents=True, exist_ok=True)
            potential.save(
                potential_cache,
                trap=configuration.definition.kind.value,
                central_electrodes=configuration.central_electrodes,
            )

    context = SimulationContext(field, potential, profile)
    if target_trapped is None:
        result = run_detailed_simulation(configuration, case_id, context, settings).summary
    else:
        result = run_until_trapped(
            configuration,
            case_id,
            context,
            target_trapped,
            settings,
            batch_size=batch_size,
        )
    result.metadata.update(
        {
            "field_input_names": (
                [f"Uniform {uniform_b_t:.12g} T"]
                if case.field_mode is FieldMode.UNIFORM
                else [path.name for path in field_tables(bfield)]
                if bfield.is_dir()
                else [bfield.name]
            ),
            "beam_image_id": beam_npy.name if profile is not None else None,
            "beam_pixel_mm": beam_pixel_mm if profile is not None else None,
            "beam_background": beam_background if profile is not None else None,
            "radial_probability": beam_convention if profile is not None else None,
            "radius_step_mm": radius_step_mm,
            "z_step_mm": z_step_mm,
            "step_periods": settings.time_step_cyclotron_multiplier,
            "radius_limit_mm": radius_limit_mm if profile is not None else None,
            "excluded_probability": profile.excluded_probability if profile is not None else 0.0,
            "divergence_angle_rad": settings.divergence_angle_rad if case.divergent_beam else None,
        }
    )
    save_result(result, output)
    if result.invalid:
        console.print(f"Unresolved trajectories: {result.invalid}. Saved diagnostic output only.")
        raise typer.Exit(2)
    console.print_json(json.dumps(result.as_dict()))
    console.print(f"Wrote {output}")


if __name__ == "__main__":
    app()
