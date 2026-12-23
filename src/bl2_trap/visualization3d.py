"""Three-dimensional trap, field-line, and guiding-center visualization."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from .constants import PHYSICAL_CONSTANTS
from .geometry import electrode_intervals, well_geometry
from .historical_legacy import source_guiding_center_mm
from .models import InitializationMode, TrajectoryMode, TrapConfiguration
from .trajectory import (
    FieldLike,
    PotentialLike,
    _axial_step,
    _rk4_field_line_step,
    initialize_invariants,
)


@dataclass(slots=True)
class TrajectoryHistory:
    status: str
    message: str
    data: pd.DataFrame
    reflection_indices: list[int]


def trace_field_line(
    field: FieldLike,
    start_xyz_mm: np.ndarray,
    *,
    z_min_mm: float = 0.0,
    z_max_mm: float = 400.0,
    step_mm: float = 1.0,
) -> np.ndarray:
    """Trace one B-field line forward and backward with the RK4 field-line equation."""
    start = np.asarray(start_xyz_mm, dtype=float)
    if start.shape != (3,) or step_mm <= 0 or z_max_mm <= z_min_mm:
        raise ValueError("invalid field-line trace settings")

    def one_side(direction: int) -> list[np.ndarray]:
        point = start.copy()
        values = [point.copy()]
        for _ in range(int(np.ceil((z_max_mm - z_min_mm) / step_mm)) + 5):
            remaining = (z_max_mm - point[2]) if direction > 0 else (point[2] - z_min_mm)
            if remaining <= 1e-10:
                break
            dz = direction * min(step_mm, remaining)
            try:
                candidate = _rk4_field_line_step(point, dz, field)
            except (ValueError, IndexError, FloatingPointError):
                break
            if not np.all(np.isfinite(candidate)):
                break
            point = candidate
            values.append(point.copy())
        return values

    lower = one_side(-1)
    upper = one_side(+1)
    return np.vstack((np.asarray(lower[::-1][:-1]), np.asarray(upper)))


def field_line_bundle(
    field: FieldLike,
    *,
    z_start_mm: float = 200.0,
    transverse_extent_mm: float = 6.0,
    grid_size: int = 5,
    z_min_mm: float = 0.0,
    z_max_mm: float = 400.0,
    step_mm: float = 2.0,
) -> list[np.ndarray]:
    if grid_size < 1 or grid_size > 17:
        raise ValueError("grid_size must lie between 1 and 17")
    coordinates = np.linspace(-transverse_extent_mm, transverse_extent_mm, grid_size)
    paths: list[np.ndarray] = []
    for x in coordinates:
        for y in coordinates:
            if np.hypot(x, y) > transverse_extent_mm * np.sqrt(2.0):
                continue
            path = trace_field_line(
                field,
                np.asarray([x, y, z_start_mm]),
                z_min_mm=z_min_mm,
                z_max_mm=z_max_mm,
                step_mm=step_mm,
            )
            if path.shape[0] > 1:
                paths.append(path)
    return paths


def _history_row(
    time_s: float,
    point: np.ndarray,
    vz: float,
    field: FieldLike,
    potential: PotentialLike,
    total_energy_ev: float,
    mu_ev_per_t: float,
    reflection: bool,
) -> dict[str, float | bool]:
    b = float(field.magnitude_t(point))
    phi = float(potential.value_v(point))
    transverse = mu_ev_per_t * b
    parallel = total_energy_ev - phi - transverse
    return {
        "time_s": float(time_s),
        "x_mm": float(point[0]),
        "y_mm": float(point[1]),
        "z_mm": float(point[2]),
        "r_mm": float(np.hypot(point[0], point[1])),
        "B_T": b,
        "potential_V": phi,
        "KE_parallel_eV": float(parallel),
        "KE_transverse_eV": float(transverse),
        "KE_total_eV": float(parallel + transverse),
        "total_energy_eV": float(total_energy_ev),
        "v_parallel_m_s": float(vz),
        "reflection": bool(reflection),
    }


def trace_guiding_center_history(
    position_mm: np.ndarray,
    velocity_m_s: np.ndarray,
    field: FieldLike,
    potential: PotentialLike,
    configuration: TrapConfiguration,
    *,
    trajectory_mode: TrajectoryMode = TrajectoryMode.CHAPTER5_RK4,
    initialization_mode: InitializationMode = InitializationMode.THESIS_LEGACY,
    z_min_mm: float = 0.0,
    z_max_mm: float = 400.0,
    time_step_multiplier: float = 5.0,
    max_steps: int = 50_000,
) -> TrajectoryHistory:
    """Record a proton guiding-center path including energies and reflections.

    The visualization path uses the dissertation's time-stepped RK4 equations.
    In ``historical_source_rk4`` mode the initial guiding-center expression and the
    source's two-reflection/escape rules are used.  This function is intended for
    inspection of one or a handful of protons, not high-statistics production.
    """
    position = np.asarray(position_mm, dtype=float)
    velocity = np.asarray(velocity_m_s, dtype=float)
    if position.shape != (3,) or velocity.shape != (3,):
        raise ValueError("position and velocity must each have shape (3,)")
    if time_step_multiplier <= 0 or max_steps <= 0:
        raise ValueError("time_step_multiplier and max_steps must be positive")
    well = well_geometry(configuration)
    b_birth = float(field.magnitude_t(position))
    if not np.isfinite(b_birth) or b_birth <= 0:
        return TrajectoryHistory("invalid", "invalid magnetic field at birth", pd.DataFrame(), [])

    source_mode = trajectory_mode is TrajectoryMode.HISTORICAL_SOURCE_RK4
    if source_mode:
        gc = source_guiding_center_mm(position, velocity, b_birth)
        b_gc = float(field.magnitude_t(gc))
        phi0 = float(potential.value_v(gc))
        v_perp = float(np.hypot(velocity[0], velocity[1]))
        transverse0 = (
            0.5 * PHYSICAL_CONSTANTS.proton_mass_kg * v_perp**2 / PHYSICAL_CONSTANTS.proton_charge_c
        )
        longitudinal0 = (
            0.5
            * PHYSICAL_CONSTANTS.proton_mass_kg
            * float(velocity[2]) ** 2
            / PHYSICAL_CONSTANTS.proton_charge_c
        )
        total_energy = transverse0 + longitudinal0 + phi0
        mu_ev_per_t = transverse0 / b_gc
        vz = float(velocity[2])
    else:
        state = initialize_invariants(
            position, velocity, field, potential, mode=initialization_mode
        )
        gc = state.guiding_center_mm.copy()
        total_energy = state.total_energy_ev
        mu_ev_per_t = state.magnetic_moment_ev_per_t
        vz = state.parallel_velocity_m_s
        b_gc = state.field_t

    cyclotron_period = (
        2.0
        * np.pi
        * PHYSICAL_CONSTANTS.proton_mass_kg
        / (PHYSICAL_CONSTANTS.proton_charge_c * b_birth)
    )
    dt = time_step_multiplier * cyclotron_period
    point = gc.copy()
    previous_point = point.copy()
    previous_vz = vz
    time_s = 0.0
    reflections = 0
    reflected_upstream = False
    reflected_downstream = False
    reflection_indices: list[int] = []
    rows = [_history_row(time_s, point, vz, field, potential, total_energy, mu_ev_per_t, False)]
    birth_z = float(gc[2])

    if birth_z < well.mirror_low_mm and vz < 0:
        return TrajectoryHistory(
            "escaped_downstream",
            "born downstream of mirror with negative vz",
            pd.DataFrame(rows),
            [],
        )
    if birth_z > well.door_high_mm and vz > 0:
        return TrajectoryHistory(
            "escaped_upstream", "born upstream of door with positive vz", pd.DataFrame(rows), []
        )

    for _ in range(max_steps):
        previous_point = point.copy()
        previous_vz = vz
        dz_mm = _axial_step(point[2], vz * dt * 1e3, z_min_mm, z_max_mm)
        elapsed = dt if vz == 0 else dz_mm / (1e3 * vz)
        try:
            candidate = _rk4_field_line_step(point, dz_mm, field)
            b = float(field.magnitude_t(candidate))
            phi = float(potential.value_v(candidate))
        except (ValueError, IndexError, FloatingPointError) as exc:
            return TrajectoryHistory(
                "invalid",
                f"trajectory interpolation failed: {exc}",
                pd.DataFrame(rows),
                reflection_indices,
            )
        time_s += elapsed
        transverse = mu_ev_per_t * b
        parallel = total_energy - phi - transverse
        if not np.isfinite(parallel):
            return TrajectoryHistory(
                "invalid", "non-finite longitudinal energy", pd.DataFrame(rows), reflection_indices
            )

        if parallel < 0.0:
            rows.append(
                _history_row(
                    time_s,
                    candidate,
                    previous_vz,
                    field,
                    potential,
                    total_energy,
                    mu_ev_per_t,
                    True,
                )
            )
            reflections += 1
            reflected_upstream |= previous_vz > 0.0
            reflected_downstream |= previous_vz < 0.0
            reflection_indices.append(len(rows) - 1)
            point = previous_point
            vz = -previous_vz
            rows.append(
                _history_row(time_s, point, vz, field, potential, total_energy, mu_ev_per_t, True)
            )
            if (source_mode and reflections >= 2) or (
                not source_mode and reflected_upstream and reflected_downstream
            ):
                return TrajectoryHistory(
                    "trapped",
                    "verified upstream and downstream turning points found",
                    pd.DataFrame(rows),
                    reflection_indices,
                )
            if birth_z < well.mirror_low_mm and velocity[2] > 0:
                return TrajectoryHistory(
                    "escaped_downstream",
                    "outside-mirror birth escaped after first reflection",
                    pd.DataFrame(rows),
                    reflection_indices,
                )
            if birth_z > well.door_high_mm and velocity[2] < 0:
                return TrajectoryHistory(
                    "escaped_upstream",
                    "outside-door birth escaped after first reflection",
                    pd.DataFrame(rows),
                    reflection_indices,
                )
            continue

        speed = float(
            np.sqrt(
                2.0
                * parallel
                * PHYSICAL_CONSTANTS.proton_charge_c
                / PHYSICAL_CONSTANTS.proton_mass_kg
            )
        )
        vz = float(np.copysign(speed, previous_vz))
        point = candidate
        rows.append(
            _history_row(time_s, point, vz, field, potential, total_energy, mu_ev_per_t, False)
        )

        if point[2] <= z_min_mm:
            return TrajectoryHistory(
                "escaped_downstream",
                "guiding center left the modeled domain",
                pd.DataFrame(rows),
                reflection_indices,
            )
        if point[2] >= z_max_mm:
            return TrajectoryHistory(
                "escaped_upstream",
                "guiding center left the modeled domain",
                pd.DataFrame(rows),
                reflection_indices,
            )
        if well.mirror_low_mm < birth_z < well.door_high_mm:
            if point[2] < well.mirror_low_mm:
                return TrajectoryHistory(
                    "escaped_downstream",
                    "escaped through mirror",
                    pd.DataFrame(rows),
                    reflection_indices,
                )
            if point[2] > well.door_high_mm:
                return TrajectoryHistory(
                    "escaped_upstream",
                    "escaped through door",
                    pd.DataFrame(rows),
                    reflection_indices,
                )

    return TrajectoryHistory(
        "invalid", "maximum visualization steps reached", pd.DataFrame(rows), reflection_indices
    )


def _electrode_role(configuration: TrapConfiguration, index: int) -> str:
    d = configuration.definition.door_electrodes
    door = set(range(configuration.door_start_electrode, configuration.door_start_electrode + d))
    central_start = configuration.door_start_electrode + d
    central = set(range(central_start, central_start + configuration.central_electrodes))
    mirror_start = central_start + configuration.central_electrodes
    mirror = set(range(mirror_start, mirror_start + d))
    if index in door:
        return "door"
    if index in mirror:
        return "mirror"
    if index in central:
        return "central"
    return "grounded_outside"


def _add_electrodes(figure: go.Figure, configuration: TrapConfiguration) -> None:
    theta = np.linspace(0.0, 2.0 * np.pi, 42)
    radius = configuration.definition.inner_radius_mm
    role_style = {
        "door": ("#ef8354", 0.23),
        "mirror": ("#ef8354", 0.23),
        "central": ("#74c69d", 0.12),
        "grounded_outside": ("#adb5bd", 0.07),
    }
    for interval in electrode_intervals(configuration):
        role = _electrode_role(configuration, interval.index)
        color, opacity = role_style[role]
        z = np.vstack((np.full(theta.size, interval.low_mm), np.full(theta.size, interval.high_mm)))
        x = np.vstack((radius * np.cos(theta), radius * np.cos(theta)))
        y = np.vstack((radius * np.sin(theta), radius * np.sin(theta)))
        figure.add_trace(
            go.Surface(
                x=x,
                y=y,
                z=z,
                surfacecolor=np.zeros_like(z),
                colorscale=[[0.0, color], [1.0, color]],
                showscale=False,
                opacity=opacity,
                hovertemplate=f"Electrode {interval.index}<br>{role}<br>z={interval.low_mm:.1f}–{interval.high_mm:.1f} mm<extra></extra>",
                name=f"E{interval.index}",
                showlegend=False,
            )
        )


def _add_potential_slice(
    figure: go.Figure,
    potential: PotentialLike,
    configuration: TrapConfiguration,
    *,
    z_min_mm: float,
    z_max_mm: float,
    radial_extent_mm: float,
) -> None:
    x = np.linspace(-radial_extent_mm, radial_extent_mm, 44)
    z = np.linspace(z_min_mm, z_max_mm, 140)
    xx, zz = np.meshgrid(x, z, indexing="ij")
    points = np.column_stack((xx.ravel(), np.zeros(xx.size), zz.ravel()))
    try:
        phi = np.asarray(potential.value_v(points), dtype=float).reshape(xx.shape)
    except (ValueError, IndexError):
        return
    yy = np.zeros_like(xx)
    figure.add_trace(
        go.Surface(
            x=xx,
            y=yy,
            z=zz,
            surfacecolor=phi,
            colorscale="Turbo",
            opacity=0.28,
            colorbar=dict(title="φ (V)", len=0.48, x=1.02),
            name="Potential slice y=0",
            hovertemplate="x=%{x:.2f} mm<br>z=%{z:.1f} mm<br>φ=%{surfacecolor:.1f} V<extra></extra>",
            showscale=True,
        )
    )


def _add_potential_isosurfaces(
    figure: go.Figure,
    potential: PotentialLike,
    configuration: TrapConfiguration,
    *,
    z_min_mm: float,
    z_max_mm: float,
    radial_extent_mm: float,
) -> None:
    """Add lightweight 3-D electrostatic-potential isosurfaces.

    The electrostatic model is axisymmetric in ``r,z``.  For visualization we
    reconstruct a modest Cartesian volume inside the electrode bore and render
    a few translucent isopotential shells.  Points outside the cylindrical
    interpolation domain are left as NaN so the plot never extrapolates the
    scientific potential model.
    """
    if configuration.definition.applied_voltage_v <= 0 or radial_extent_mm <= 0:
        return
    x = np.linspace(-radial_extent_mm, radial_extent_mm, 25)
    y = np.linspace(-radial_extent_mm, radial_extent_mm, 25)
    z = np.linspace(z_min_mm, z_max_mm, 92)
    xx, yy, zz = np.meshgrid(x, y, z, indexing="ij")
    radius = np.hypot(xx, yy)
    inside = radius <= radial_extent_mm
    values = np.full(xx.shape, np.nan, dtype=float)
    if not np.any(inside):
        return
    points = np.column_stack((xx[inside], yy[inside], zz[inside]))
    try:
        values[inside] = np.asarray(potential.value_v(points), dtype=float)
    except (ValueError, IndexError):
        return
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return
    vmax = float(max(np.nanmax(finite), configuration.definition.applied_voltage_v))
    if vmax <= 0:
        return
    figure.add_trace(
        go.Isosurface(
            x=xx.ravel(),
            y=yy.ravel(),
            z=zz.ravel(),
            value=values.ravel(),
            isomin=0.18 * vmax,
            isomax=0.86 * vmax,
            surface_count=4,
            colorscale="Turbo",
            opacity=0.09,
            caps=dict(x_show=False, y_show=False, z_show=False),
            showscale=False,
            name="φ isosurfaces",
            hovertemplate="x=%{x:.2f} mm<br>y=%{y:.2f} mm<br>z=%{z:.1f} mm<br>φ=%{value:.1f} V<extra></extra>",
        )
    )


def trap_scene_figure(
    configuration: TrapConfiguration,
    field: FieldLike,
    potential: PotentialLike,
    *,
    field_lines: list[np.ndarray] | None = None,
    histories: list[TrajectoryHistory] | None = None,
    birth_events: pd.DataFrame | None = None,
    show_potential_slice: bool = True,
    show_potential_volume: bool = False,
    z_min_mm: float = 0.0,
    z_max_mm: float = 400.0,
) -> go.Figure:
    """Interactive 3-D scene of electrodes, potential, B lines, and GC paths."""
    fig = go.Figure()
    _add_electrodes(fig, configuration)
    radial_extent = max(0.05, configuration.definition.inner_radius_mm * 0.95)
    available_radius = getattr(potential, "radius_mm", None)
    if available_radius is not None:
        radial_grid = np.asarray(available_radius, dtype=float)
        if radial_grid.size and np.any(np.isfinite(radial_grid)):
            radial_extent = min(radial_extent, float(np.nanmax(radial_grid)))
    if show_potential_slice:
        _add_potential_slice(
            fig,
            potential,
            configuration,
            z_min_mm=z_min_mm,
            z_max_mm=z_max_mm,
            radial_extent_mm=radial_extent,
        )
    if show_potential_volume:
        _add_potential_isosurfaces(
            fig,
            potential,
            configuration,
            z_min_mm=z_min_mm,
            z_max_mm=z_max_mm,
            radial_extent_mm=radial_extent,
        )
    for index, path in enumerate(field_lines or []):
        fig.add_trace(
            go.Scatter3d(
                x=path[:, 0],
                y=path[:, 1],
                z=path[:, 2],
                mode="lines",
                line=dict(width=2, color="rgba(42,111,151,0.42)"),
                hoverinfo="skip",
                name="B field line" if index == 0 else f"B field line {index + 1}",
                showlegend=index == 0,
            )
        )
    status_color = {
        "trapped": "#00a896",
        "escaped_upstream": "#f77f00",
        "escaped_downstream": "#d62828",
        "invalid": "#6c757d",
    }
    if birth_events is not None and not birth_events.empty:
        required = {"x_birth_mm", "y_birth_mm", "z_birth_mm", "status"}
        if not required.issubset(birth_events.columns):
            raise ValueError("birth_events is missing required 3-D event columns")
        # A bounded event reservoir is used by production runs, so these points
        # are actual events from that run without sending hundreds of thousands
        # of markers to the browser.
        for event_status, frame in birth_events.groupby("status", sort=False):
            color = status_color.get(str(event_status), "#6c757d")
            custom_columns = [
                column
                for column in ("proton_id", "kinetic_energy_ev", "r_birth_mm")
                if column in frame
            ]
            customdata = frame[custom_columns].to_numpy() if custom_columns else None
            hover = "x=%{x:.3f} mm<br>y=%{y:.3f} mm<br>z=%{z:.2f} mm"
            if custom_columns:
                hover += "<br>event=%{customdata[0]}"
                if len(custom_columns) > 1:
                    hover += "<br>T=%{customdata[1]:.2f} eV"
                if len(custom_columns) > 2:
                    hover += "<br>r=%{customdata[2]:.3f} mm"
            fig.add_trace(
                go.Scatter3d(
                    x=frame["x_birth_mm"],
                    y=frame["y_birth_mm"],
                    z=frame["z_birth_mm"],
                    mode="markers",
                    marker=dict(size=2.7, color=color, opacity=0.62),
                    customdata=customdata,
                    hovertemplate=hover + "<extra></extra>",
                    name=f"Birth: {str(event_status).replace('_', ' ')}",
                )
            )
    for index, history in enumerate(histories or []):
        if history.data.empty:
            continue
        frame = history.data
        color = status_color.get(history.status, "#6c757d")
        fig.add_trace(
            go.Scatter3d(
                x=frame["x_mm"],
                y=frame["y_mm"],
                z=frame["z_mm"],
                mode="lines",
                line=dict(width=6, color=color),
                name=f"Proton {index + 1}: {history.status}",
                customdata=np.column_stack(
                    (frame["time_s"], frame["KE_parallel_eV"], frame["potential_V"], frame["B_T"])
                ),
                hovertemplate=(
                    "x=%{x:.3f} mm<br>y=%{y:.3f} mm<br>z=%{z:.2f} mm"
                    "<br>t=%{customdata[0]:.3e} s<br>KE∥=%{customdata[1]:.2f} eV"
                    "<br>φ=%{customdata[2]:.2f} V<br>|B|=%{customdata[3]:.4f} T<extra></extra>"
                ),
            )
        )
        fig.add_trace(
            go.Scatter3d(
                x=[frame.iloc[0]["x_mm"]],
                y=[frame.iloc[0]["y_mm"]],
                z=[frame.iloc[0]["z_mm"]],
                mode="markers",
                marker=dict(size=6, color=color, symbol="diamond"),
                name=f"Birth {index + 1}",
                showlegend=False,
            )
        )
        if history.reflection_indices:
            refl = frame.iloc[[i for i in history.reflection_indices if i < len(frame)]]
            fig.add_trace(
                go.Scatter3d(
                    x=refl["x_mm"],
                    y=refl["y_mm"],
                    z=refl["z_mm"],
                    mode="markers",
                    marker=dict(size=7, color="#ffd166", symbol="x"),
                    name=f"Reflections {index + 1}",
                    showlegend=index == 0,
                )
            )
    scene_extent = configuration.definition.inner_radius_mm * 1.12
    fig.update_layout(
        title="Proton trap and magnetic field lines (transverse scale enlarged)",
        scene=dict(
            xaxis_title="x (mm)",
            yaxis_title="y (mm)",
            zaxis_title="magnet z (mm)",
            xaxis=dict(range=[-scene_extent, scene_extent]),
            yaxis=dict(range=[-scene_extent, scene_extent]),
            zaxis=dict(range=[z_min_mm, z_max_mm]),
            aspectmode="manual",
            aspectratio=dict(x=0.36, y=0.36, z=2.2),
            camera=dict(eye=dict(x=1.4, y=1.35, z=0.72)),
        ),
        height=780,
        margin=dict(l=0, r=0, t=55, b=0),
        legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="left", x=0),
    )
    return fig


def animated_history_figure(history: TrajectoryHistory, *, max_frames: int = 120) -> go.Figure:
    """Animate one guiding-center history with a play button and time slider."""
    if history.data.empty:
        return go.Figure()
    data = history.data.reset_index(drop=True)
    indices = np.unique(np.linspace(0, len(data) - 1, min(max_frames, len(data)), dtype=int))
    first = data.iloc[:1]
    fig = go.Figure(
        data=[
            go.Scatter3d(
                x=first["x_mm"],
                y=first["y_mm"],
                z=first["z_mm"],
                mode="lines+markers",
                marker=dict(size=5),
                line=dict(width=5),
                name="Guiding center",
            )
        ]
    )
    frames = []
    for idx in indices:
        subset = data.iloc[: idx + 1]
        frames.append(
            go.Frame(
                name=str(idx),
                data=[
                    go.Scatter3d(
                        x=subset["x_mm"], y=subset["y_mm"], z=subset["z_mm"], mode="lines+markers"
                    )
                ],
            )
        )
    fig.frames = frames
    fig.update_layout(
        title=dict(text="Guiding-center trajectory", y=0.02, x=0.5, xanchor="center"),
        scene=dict(
            xaxis_title="x (mm)", yaxis_title="y (mm)", zaxis_title="z (mm)", aspectmode="data"
        ),
        height=650,
        margin=dict(l=20, r=20, t=105, b=95),
        legend=dict(orientation="h", y=1.15, x=0.0, yanchor="bottom"),
        updatemenus=[
            dict(
                type="buttons",
                showactive=False,
                direction="left",
                x=0.0,
                y=1.05,
                buttons=[
                    dict(
                        label="▶ Play",
                        method="animate",
                        args=[
                            None,
                            {"frame": {"duration": 45, "redraw": True}, "fromcurrent": True},
                        ],
                    ),
                    dict(
                        label="❚❚ Pause",
                        method="animate",
                        args=[
                            [None],
                            {"frame": {"duration": 0, "redraw": False}, "mode": "immediate"},
                        ],
                    ),
                ],
            )
        ],
        sliders=[
            dict(
                steps=[
                    dict(
                        method="animate",
                        args=[
                            [str(idx)],
                            {"mode": "immediate", "frame": {"duration": 0, "redraw": True}},
                        ],
                        label=f"{data.iloc[idx]['time_s'] * 1e6:.2f} μs",
                    )
                    for idx in indices
                ],
                currentvalue={"prefix": "t = "},
                pad={"t": 42},
            )
        ],
    )
    return fig


def animated_trap_scene_figure(
    configuration: TrapConfiguration,
    field: FieldLike,
    potential: PotentialLike,
    history: TrajectoryHistory,
    *,
    field_lines: list[np.ndarray] | None = None,
    show_potential_slice: bool = True,
    show_potential_volume: bool = False,
    z_min_mm: float = 0.0,
    z_max_mm: float = 400.0,
    max_frames: int = 140,
    frame_duration_ms: int = 55,
) -> go.Figure:
    """Animate a proton guiding center *inside* the complete BL2 3-D scene.

    Unlike :func:`animated_history_figure`, this figure keeps the segmented
    electrodes, potential slice, and magnetic-field lines visible while the
    proton moves.  The complete path is shown faintly for spatial context, a
    bright trail grows behind the current point, and the current proton marker
    carries time/field/potential/energy values in its hover data.

    The animation is a guiding-center visualization, not a rendering of the
    proton's microscopic cyclotron helix.
    """
    if history.data.empty:
        return trap_scene_figure(
            configuration,
            field,
            potential,
            field_lines=field_lines,
            histories=[],
            show_potential_slice=show_potential_slice,
            show_potential_volume=show_potential_volume,
            z_min_mm=z_min_mm,
            z_max_mm=z_max_mm,
        )
    if max_frames < 2:
        raise ValueError("max_frames must be at least 2")
    if frame_duration_ms < 0:
        raise ValueError("frame_duration_ms must be non-negative")

    data = history.data.reset_index(drop=True)
    indices = np.unique(np.linspace(0, len(data) - 1, min(max_frames, len(data)), dtype=int))
    status_color = {
        "trapped": "#00a896",
        "escaped_upstream": "#f77f00",
        "escaped_downstream": "#d62828",
        "invalid": "#6c757d",
    }
    color = status_color.get(history.status, "#2ec4b6")

    # Build the static physical scene first; animation frames will update only
    # the final two traces, keeping redraw cost manageable in a browser.
    fig = trap_scene_figure(
        configuration,
        field,
        potential,
        field_lines=field_lines,
        histories=[],
        show_potential_slice=show_potential_slice,
        show_potential_volume=show_potential_volume,
        z_min_mm=z_min_mm,
        z_max_mm=z_max_mm,
    )
    # Keep the caption clear of the playback controls above the plot.
    fig.update_layout(
        title=dict(text="Proton guiding center in the trap", y=0.02, x=0.5, xanchor="center")
    )

    # Faint complete trajectory gives the viewer a spatial reference while the
    # moving marker/trail makes the time evolution intuitive.
    fig.add_trace(
        go.Scatter3d(
            x=data["x_mm"],
            y=data["y_mm"],
            z=data["z_mm"],
            mode="lines",
            line=dict(width=2, color="rgba(35,55,72,0.28)"),
            name="Complete GC path",
            hoverinfo="skip",
        )
    )

    first = data.iloc[:1]
    trail_index = len(fig.data)
    fig.add_trace(
        go.Scatter3d(
            x=first["x_mm"],
            y=first["y_mm"],
            z=first["z_mm"],
            mode="lines",
            line=dict(width=7, color=color),
            name="Traversed GC path",
            hoverinfo="skip",
        )
    )
    marker_index = len(fig.data)
    first_row = data.iloc[0]
    first_custom = np.array(
        [
            [
                first_row["time_s"],
                first_row["B_T"],
                first_row["potential_V"],
                first_row["KE_parallel_eV"],
                first_row["KE_transverse_eV"],
                first_row["KE_total_eV"],
                first_row["total_energy_eV"],
            ]
        ]
    )
    fig.add_trace(
        go.Scatter3d(
            x=[first_row["x_mm"]],
            y=[first_row["y_mm"]],
            z=[first_row["z_mm"]],
            mode="markers",
            marker=dict(size=9, color=color, line=dict(width=2, color="#17324d")),
            name="Current proton GC",
            customdata=first_custom,
            hovertemplate=(
                "GC x=%{x:.3f} mm<br>GC y=%{y:.3f} mm<br>GC z=%{z:.3f} mm"
                "<br>t=%{customdata[0]:.4e} s<br>|B|=%{customdata[1]:.6f} T"
                "<br>φ=%{customdata[2]:.3f} V<br>KE∥=%{customdata[3]:.3f} eV"
                "<br>KE⊥=%{customdata[4]:.3f} eV<br>KE=%{customdata[5]:.3f} eV"
                "<br>Etotal=%{customdata[6]:.3f} eV<extra></extra>"
            ),
        )
    )

    frames: list[go.Frame] = []
    slider_steps: list[dict[str, object]] = []
    for idx in indices:
        subset = data.iloc[: idx + 1]
        row = data.iloc[idx]
        custom = np.array(
            [
                [
                    row["time_s"],
                    row["B_T"],
                    row["potential_V"],
                    row["KE_parallel_eV"],
                    row["KE_transverse_eV"],
                    row["KE_total_eV"],
                    row["total_energy_eV"],
                ]
            ]
        )
        frame_name = str(int(idx))
        frames.append(
            go.Frame(
                name=frame_name,
                traces=[trail_index, marker_index],
                data=[
                    go.Scatter3d(
                        x=subset["x_mm"],
                        y=subset["y_mm"],
                        z=subset["z_mm"],
                        mode="lines",
                        line=dict(width=7, color=color),
                    ),
                    go.Scatter3d(
                        x=[row["x_mm"]],
                        y=[row["y_mm"]],
                        z=[row["z_mm"]],
                        mode="markers",
                        marker=dict(size=9, color=color, line=dict(width=2, color="#17324d")),
                        customdata=custom,
                        hovertemplate=(
                            "GC x=%{x:.3f} mm<br>GC y=%{y:.3f} mm<br>GC z=%{z:.3f} mm"
                            "<br>t=%{customdata[0]:.4e} s<br>|B|=%{customdata[1]:.6f} T"
                            "<br>φ=%{customdata[2]:.3f} V<br>KE∥=%{customdata[3]:.3f} eV"
                            "<br>KE⊥=%{customdata[4]:.3f} eV<br>KE=%{customdata[5]:.3f} eV"
                            "<br>Etotal=%{customdata[6]:.3f} eV<extra></extra>"
                        ),
                    ),
                ],
            )
        )
        marker = " ↺" if bool(row["reflection"]) else ""
        slider_steps.append(
            dict(
                method="animate",
                args=[
                    [frame_name],
                    {
                        "mode": "immediate",
                        "frame": {"duration": 0, "redraw": True},
                        "transition": {"duration": 0},
                    },
                ],
                label=f"{float(row['time_s']) * 1e6:.2f} μs{marker}",
            )
        )
    fig.frames = frames
    fig.update_layout(
        height=900,
        margin=dict(l=15, r=35, t=155, b=105),
        legend=dict(
            orientation="h",
            x=0.0,
            y=1.17,
            xanchor="left",
            yanchor="bottom",
        ),
        updatemenus=[
            dict(
                type="buttons",
                direction="left",
                x=0.0,
                y=1.065,
                showactive=False,
                buttons=[
                    dict(
                        label="▶ Play guiding center",
                        method="animate",
                        args=[
                            None,
                            {
                                "frame": {"duration": int(frame_duration_ms), "redraw": True},
                                "transition": {"duration": 0},
                                "fromcurrent": True,
                                "mode": "immediate",
                            },
                        ],
                    ),
                    dict(
                        label="❚❚ Pause",
                        method="animate",
                        args=[
                            [None],
                            {
                                "frame": {"duration": 0, "redraw": False},
                                "transition": {"duration": 0},
                                "mode": "immediate",
                            },
                        ],
                    ),
                ],
            )
        ],
        sliders=[
            dict(
                active=0,
                currentvalue={"prefix": "Simulation time: "},
                pad={"t": 56},
                steps=slider_steps,
            )
        ],
    )
    return fig
