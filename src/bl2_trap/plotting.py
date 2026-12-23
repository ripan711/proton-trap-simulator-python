"""Plotly figures used by the dashboard and examples."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from .models import BeamProfile
from .recoil import RecoilSpectrum


def magnetic_axis_figure(z_mm: np.ndarray, magnitude_t: np.ndarray) -> go.Figure:
    figure = px.line(x=z_mm, y=magnitude_t, labels={"x": "Axial position z (mm)", "y": "|B| (T)"})
    figure.update_layout(
        title="Calculated magnetic field along the trap axis", hovermode="x unified"
    )
    return figure


def beam_image_figure(image: np.ndarray, pixel_size_mm: float) -> go.Figure:
    height, width = image.shape
    x = np.arange(width) * pixel_size_mm
    y = np.arange(height) * pixel_size_mm
    figure = px.imshow(
        image,
        x=x,
        y=y,
        origin="lower",
        aspect="equal",
        labels={"x": "x (mm)", "y": "y (mm)", "color": "Intensity"},
    )
    figure.update_layout(
        title="Beam intensity before subtraction", coloraxis_colorbar_title="Intensity (a.u.)"
    )
    figure.update_yaxes(scaleanchor="x", scaleratio=1)
    return figure


def radial_profile_figure(profile: BeamProfile) -> go.Figure:
    frame = pd.DataFrame(
        {
            "Radius (mm)": profile.radius_mm,
            "Mean intensity": profile.intensity,
            "Radial probability": profile.radial_pdf,
        }
    )
    figure = go.Figure()
    figure.add_trace(
        go.Scatter(
            x=frame["Radius (mm)"], y=frame["Mean intensity"], name="Mean intensity", yaxis="y"
        )
    )
    figure.add_trace(
        go.Scatter(
            x=frame["Radius (mm)"],
            y=frame["Radial probability"],
            name="Radial probability",
            yaxis="y2",
        )
    )
    figure.update_layout(
        title=f"Radial beam profile ({profile.probability_convention})",
        xaxis_title="Radius (mm)",
        yaxis={"title": "Mean intensity"},
        yaxis2={"title": "Probability per bin", "overlaying": "y", "side": "right"},
        hovermode="x unified",
    )
    return figure


def correction_factor_figure(frame: pd.DataFrame, trap_label: str) -> go.Figure:
    figure = px.scatter(
        frame,
        x="central_electrodes",
        y="correction_factor",
        error_y="statistical_uncertainty",
        labels={
            "central_electrodes": "Central grounded electrodes",
            "correction_factor": "Correction factor",
        },
        title=f"Reported trap-nonlinearity correction factors — {trap_label}",
    )
    figure.update_traces(mode="lines+markers")
    return figure


def potential_surface_figure(
    radius_mm: np.ndarray, z_mm: np.ndarray, potential_v: np.ndarray
) -> go.Figure:
    figure = go.Figure(data=[go.Heatmap(x=z_mm, y=radius_mm, z=potential_v)])
    figure.update_layout(
        title="Electrostatic potential φ(r,z)", xaxis_title="z (mm)", yaxis_title="r (mm)"
    )
    return figure


def magnetic_components_figure(
    field,
    *,
    x_mm: float = 0.0,
    y_values_mm: list[float] | None = None,
    z_min_mm: float = 0.0,
    z_max_mm: float = 400.0,
) -> go.Figure:
    """Plot Bx, By and Bz versus z for one or several transverse lines."""
    y_values = y_values_mm or [0.0]
    if hasattr(field, "z_m"):
        z_mm = np.asarray(field.z_m, dtype=float) * 1e3
    else:
        if z_max_mm <= z_min_mm:
            raise ValueError("z_max_mm must exceed z_min_mm")
        z_mm = np.linspace(z_min_mm, z_max_mm, 401)
    fig = go.Figure()
    dash = {"Bx": "dot", "By": "dash", "Bz": "solid"}
    for y in y_values:
        pts = np.column_stack((np.full(z_mm.size, x_mm), np.full(z_mm.size, y), z_mm))
        vectors = np.asarray(field.vector_t(pts), dtype=float)
        for component, column in (("Bx", 0), ("By", 1), ("Bz", 2)):
            fig.add_trace(
                go.Scatter(
                    x=z_mm,
                    y=vectors[:, column],
                    mode="lines",
                    name=f"{component} · y={y:g} mm",
                    line=dict(dash=dash[component]),
                    hovertemplate=f"{component}=%{{y:.6f}} T<br>z=%{{x:.1f}} mm<extra></extra>",
                )
            )
    fig.update_layout(
        title="Magnetic-field components along z",
        xaxis_title="Magnet coordinate z (mm)",
        yaxis_title="Field component (T)",
        hovermode="x unified",
        legend=dict(orientation="h"),
    )
    return fig


def beam_roi_figure(
    image: np.ndarray,
    pixel_size_mm: float,
    rectangles: list[tuple[int, int, int, int]] | None = None,
    *,
    title: str = "Beam image and selected background regions",
) -> go.Figure:
    """Beam image with rectangular background ROIs overlaid."""
    fig = beam_image_figure(image, pixel_size_mm)
    fig.update_layout(title=title)
    for index, (x0, x1, y0, y1) in enumerate(rectangles or []):
        fig.add_shape(
            type="rect",
            x0=(x0 - 0.5) * pixel_size_mm,
            x1=(x1 - 0.5) * pixel_size_mm,
            y0=(y0 - 0.5) * pixel_size_mm,
            y1=(y1 - 0.5) * pixel_size_mm,
            line=dict(color="#55f991", width=2),
            fillcolor="rgba(85,249,145,0.04)",
        )
        fig.add_annotation(
            x=(x0 + x1 - 1) * 0.5 * pixel_size_mm,
            y=(y0 + y1 - 1) * 0.5 * pixel_size_mm,
            text=f"BG {index + 1}",
            showarrow=False,
            font=dict(color="#55f991", size=11),
        )
    return fig


def event_energy_histogram(
    events: pd.DataFrame,
    *,
    bins: int = 80,
    spectrum: RecoilSpectrum | None = None,
    observed_edges_ev: np.ndarray | None = None,
    observed_counts: np.ndarray | None = None,
) -> go.Figure:
    """Compare all accumulated decay vertices with the selected recoil spectrum."""
    energies = np.asarray(events.get("kinetic_energy_ev", []), dtype=float)
    energies = energies[np.isfinite(energies)]
    endpoint = float(spectrum.endpoint_ev) if spectrum is not None else 751.0
    edges = (
        np.asarray(observed_edges_ev, dtype=float)
        if observed_edges_ev is not None
        else np.linspace(0.0, endpoint, bins + 1)
    )
    counts = (
        np.asarray(observed_counts, dtype=float)
        if observed_counts is not None
        else np.histogram(energies, bins=edges)[0].astype(float)
    )
    if edges.size != counts.size + 1:
        raise ValueError("energy histogram edges/counts have incompatible sizes")
    total_observed = int(round(float(counts.sum())))
    probability = counts / counts.sum() if counts.sum() else counts
    centers = 0.5 * (edges[:-1] + edges[1:])
    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=centers,
            y=probability,
            width=np.diff(edges) * 0.94,
            name=f"All produced decay vertices (N={total_observed:,})",
            marker_color="#0d7680",
            opacity=0.74,
            hovertemplate="Energy=%{x:.2f} eV<br>Probability/bin=%{y:.6f}<extra></extra>",
        )
    )
    if spectrum is not None:
        expected = np.diff(np.interp(edges, spectrum.energy_ev, spectrum.cdf))
        fig.add_trace(
            go.Scatter(
                x=centers,
                y=expected,
                mode="lines",
                name="Nachtmann-spectrum expectation",
                line=dict(color="#d62828", width=3),
                hovertemplate="Energy=%{x:.2f} eV<br>Expected probability/bin=%{y:.6f}<extra></extra>",
            )
        )
    fig.update_layout(
        title="Kinetic-energy distribution of all produced decay vertices",
        xaxis_title="Proton kinetic energy (eV)",
        yaxis_title="Probability per bin",
        barmode="overlay",
        legend=dict(orientation="h", y=1.02, x=0.0, yanchor="bottom"),
    )
    return fig


def event_radius_histogram(
    events: pd.DataFrame,
    *,
    bins: int = 70,
    profile: BeamProfile | None = None,
    divergent: bool = False,
    upstream_radius_mm: float = 3.31,
    divergence_angle_rad: float = 0.0,
    upstream_z_mm: float = 400.0,
    z_min_mm: float = 0.0,
    z_max_mm: float = 400.0,
    observed_edges_mm: np.ndarray | None = None,
    observed_counts: np.ndarray | None = None,
) -> go.Figure:
    """Compare all birth radii with the selected (and, if needed, diverged) beam model."""
    radii = np.asarray(events.get("r_birth_mm", []), dtype=float)
    radii = radii[np.isfinite(radii)]
    expected_radii = np.empty(0, dtype=float)
    expected_weights = np.empty(0, dtype=float)
    if profile is not None:
        base_radii = np.asarray(profile.radius_mm, dtype=float)
        intensity = np.clip(
            np.asarray(
                profile.radial_pdf,
                dtype=float,
            ),
            0.0,
            None,
        )
        quadrature_width = np.gradient(base_radii)
        quadrature_width[[0, -1]] *= 0.5
        base_weights = intensity * quadrature_width
        if base_weights.sum() > 0:
            base_weights /= base_weights.sum()
        if divergent:
            z_grid = np.linspace(z_min_mm, z_max_mm, 161)
            scale = (
                1.0 + (upstream_z_mm - z_grid) * np.tan(divergence_angle_rad) / upstream_radius_mm
            )
            expected_radii = (base_radii[:, None] * scale[None, :]).ravel()
            expected_weights = np.repeat(base_weights, z_grid.size) / z_grid.size
        else:
            expected_radii = base_radii
            expected_weights = base_weights
    if observed_edges_mm is not None:
        edges = np.asarray(observed_edges_mm, dtype=float)
    else:
        maximum = max(
            float(np.max(radii)) if radii.size else 0.0,
            float(np.max(expected_radii)) if expected_radii.size else 0.0,
            0.5,
        )
        edges = np.linspace(0.0, maximum * 1.04, bins + 1)
    counts = (
        np.asarray(observed_counts, dtype=float)
        if observed_counts is not None
        else np.histogram(radii, bins=edges)[0].astype(float)
    )
    if edges.size != counts.size + 1:
        raise ValueError("radial histogram edges/counts have incompatible sizes")
    total_observed = int(round(float(counts.sum())))
    observed = counts / counts.sum() if counts.sum() else counts
    centers = 0.5 * (edges[:-1] + edges[1:])
    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=centers,
            y=observed,
            width=np.diff(edges) * 0.94,
            name=f"All produced decay vertices (N={total_observed:,})",
            marker_color="#3f5f91",
            opacity=0.74,
            hovertemplate="r=%{x:.3f} mm<br>Probability/bin=%{y:.6f}<extra></extra>",
        )
    )
    if expected_radii.size:
        expected, _ = np.histogram(expected_radii, bins=edges, weights=expected_weights)
        if expected.sum():
            expected /= expected.sum()
        label = (
            "Diverged beam-model expectation" if divergent else "Selected beam-profile expectation"
        )
        fig.add_trace(
            go.Scatter(
                x=centers,
                y=expected,
                mode="lines",
                name=label,
                line=dict(color="#d98a2b", width=3),
                hovertemplate="r=%{x:.3f} mm<br>Expected probability/bin=%{y:.6f}<extra></extra>",
            )
        )
    else:
        fig.add_vline(x=0.0, line=dict(color="#d98a2b", width=3, dash="dash"))
        fig.add_annotation(
            x=0.0,
            y=1.0,
            yref="paper",
            text="Line-beam model: r = 0",
            showarrow=False,
            xanchor="left",
            font=dict(color="#a25b00"),
        )
    fig.update_layout(
        title="Radial distribution of all produced decay vertices",
        xaxis_title="Birth radius r (mm)",
        yaxis_title="Probability per bin",
        barmode="overlay",
        legend=dict(orientation="h", y=1.02, x=0.0, yanchor="bottom"),
    )
    return fig


def event_xy_figure(events: pd.DataFrame) -> go.Figure:
    fig = px.scatter(
        events,
        x="x_birth_mm",
        y="y_birth_mm",
        color="status",
        hover_data=["proton_id", "kinetic_energy_ev", "z_birth_mm"],
        labels={"x_birth_mm": "x birth coordinate (mm)", "y_birth_mm": "y birth coordinate (mm)"},
        title="Birth-point distribution in the x–y plane",
    )
    fig.update_traces(marker=dict(size=5, opacity=0.65))
    fig.update_yaxes(scaleanchor="x", scaleratio=1)
    return fig


def event_xy_density_figure(events: pd.DataFrame, *, bins: int = 70) -> go.Figure:
    """Two-dimensional x-y birth-point histogram matching the legacy panel intent."""
    if events.empty:
        fig = go.Figure()
        fig.update_layout(
            title="2-D density of proton birth points",
            xaxis_title="x birth coordinate (mm)",
            yaxis_title="y birth coordinate (mm)",
        )
        return fig
    x = np.asarray(events["x_birth_mm"], dtype=float)
    y = np.asarray(events["y_birth_mm"], dtype=float)
    extent = max(float(np.max(np.abs(x))), float(np.max(np.abs(y))))
    if extent < 1e-9:
        figure = go.Figure(
            go.Scatter(
                x=[0.0],
                y=[0.0],
                mode="markers",
                marker=dict(size=16, color="#0d7680"),
                name=f"{len(events):,} coincident vertices",
                hovertemplate=f"x=0 mm<br>y=0 mm<br>{len(events):,} vertices<extra></extra>",
            )
        )
        figure.update_layout(
            title="Line-beam birth points: every vertex lies at x = y = 0",
            xaxis_title="x birth coordinate (mm)",
            yaxis_title="y birth coordinate (mm)",
            xaxis=dict(range=[-0.5, 0.5]),
            yaxis=dict(range=[-0.5, 0.5], scaleanchor="x", scaleratio=1),
        )
        return figure
    figure = px.density_heatmap(
        events,
        x="x_birth_mm",
        y="y_birth_mm",
        nbinsx=bins,
        nbinsy=bins,
        marginal_x="histogram",
        marginal_y="histogram",
        labels={"x_birth_mm": "x birth coordinate (mm)", "y_birth_mm": "y birth coordinate (mm)"},
        title="2-D density of proton birth points",
    )
    padded_extent = extent * 1.06
    figure.layout.xaxis.update(range=[-padded_extent, padded_extent])
    figure.layout.yaxis.update(range=[-padded_extent, padded_extent], scaleanchor="x", scaleratio=1)
    return figure


def event_xyz_figure(events: pd.DataFrame) -> go.Figure:
    fig = px.scatter_3d(
        events,
        x="x_birth_mm",
        y="y_birth_mm",
        z="z_birth_mm",
        color="status",
        hover_data=["proton_id", "kinetic_energy_ev", "r_birth_mm"],
        title="Proton birth positions (transverse dimensions enlarged)",
        labels={
            "status": "Outcome",
            "proton_id": "Event",
            "kinetic_energy_ev": "Energy (eV)",
            "r_birth_mm": "Radius (mm)",
        },
    )
    fig.update_traces(marker=dict(size=2.6, opacity=0.63))
    fig.update_layout(
        scene=dict(
            xaxis_title="x (mm)",
            yaxis_title="y (mm)",
            zaxis_title="z (mm)",
            aspectmode="manual",
            aspectratio=dict(x=0.35, y=0.35, z=2.2),
        )
    )
    return fig


def event_rz_figure(events: pd.DataFrame, configuration, *, status: str | None = None) -> go.Figure:
    """r-z birth-point view with the door, central region, and mirror overlaid."""
    from .geometry import well_geometry

    frame = events if status is None else events.loc[events["status"] == status]
    title_status = "all events" if status is None else status.replace("_", " ")
    fig = px.scatter(
        frame,
        x="z_birth_mm",
        y="r_birth_mm",
        color="status" if status is None else None,
        hover_data=["proton_id", "kinetic_energy_ev", "x_birth_mm", "y_birth_mm"],
        labels={"z_birth_mm": "Magnet coordinate z (mm)", "r_birth_mm": "Birth radius r (mm)"},
        title=f"Birth radius versus z — {title_status}",
    )
    fig.update_traces(marker=dict(size=4, opacity=0.62))
    well = well_geometry(configuration)
    regions = [
        (well.mirror_low_mm, well.mirror_high_mm, "Mirror", "rgba(239,131,84,0.14)"),
        (well.central_low_mm, well.central_high_mm, "Central trap", "rgba(116,198,157,0.10)"),
        (well.door_low_mm, well.door_high_mm, "Door", "rgba(239,131,84,0.14)"),
    ]
    for low, high, label, fill in regions:
        fig.add_vrect(
            x0=low,
            x1=high,
            fillcolor=fill,
            line_width=0,
            annotation_text=label,
            annotation_position="top left",
        )
    return fig


def single_proton_velocity_figure(history: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(x=history["z_mm"], y=history["v_parallel_m_s"], mode="lines", name="V∥")
    )
    if "KE_transverse_eV" in history:
        v_perp = np.sqrt(
            2.0
            * np.clip(history["KE_transverse_eV"].to_numpy(dtype=float), 0.0, None)
            * 1.602176634e-19
            / 1.67262192369e-27
        )
        fig.add_trace(go.Scatter(x=history["z_mm"], y=v_perp, mode="lines", name="V⊥"))
    fig.update_layout(
        title="Single-proton guiding-center velocity diagnostics",
        xaxis_title="z (mm)",
        yaxis_title="Velocity (m/s)",
        hovermode="x unified",
    )
    return fig


def single_proton_energy_figure(history: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    for column, label in (
        ("potential_V", "PE/q = φ"),
        ("KE_transverse_eV", "KE⊥"),
        ("KE_parallel_eV", "KE∥"),
        ("KE_total_eV", "KE total"),
        ("total_energy_eV", "Total energy"),
    ):
        if column in history:
            fig.add_trace(
                go.Scatter(x=history["z_mm"], y=history[column], mode="lines", name=label)
            )
    fig.update_layout(
        title="Single-proton energy bookkeeping along the guiding-center path",
        xaxis_title="z (mm)",
        yaxis_title="Energy / potential in eV or V for q=e",
        hovermode="x unified",
    )
    return fig
