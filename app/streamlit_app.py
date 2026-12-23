from __future__ import annotations

import hashlib
import html
import inspect
import io
import json
import secrets
import sys
import tempfile
import time
from dataclasses import asdict, replace
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from app.method_article import render_method_article  # noqa: E402
from bl2_trap.beam import (  # noqa: E402
    detect_beam_regions,
    divergence_angle,
    estimate_background,
    fit_generalized_radial_profile,
    infer_pixel_size_mm,
    load_tiff_frames,
    radial_profile,
    remove_planar_background,
    restrict_profile,
    roi_background,
    selection_to_pixel_boxes,
    threshold_diameter_mm,
    transform_intensity,
)
from bl2_trap.bfield import (  # noqa: E402
    MagneticField,
    UniformMagneticField,
    audit_bfield_directory,
    field_tables,
    load_bfield_rows,
    load_bfield_upload_rows,
)
from bl2_trap.cases import MARK_II_CASES, MARK_III_CASES, get_case  # noqa: E402
from bl2_trap.configuration_io import non_null_widget_updates, object_section  # noqa: E402
from bl2_trap.correction import (  # noqa: E402
    correction_factor,
    fraction_ratio_uncertainty,
)
from bl2_trap.diagnostics import (  # noqa: E402
    DetailedSimulationResult,
    event_frame_from_source_batch,
    run_detailed_simulation,
)
from bl2_trap.electrostatic import (  # noqa: E402
    BertramSeriesSettings,
    ElectrostaticPotential,
    boundary_potential_v,
    fixed_kmax_region_probe,
    potential_diagnostics,
)
from bl2_trap.event_archive import EventArchiveWriter  # noqa: E402
from bl2_trap.geometry import (  # noqa: E402
    MARK_II,
    MARK_III,
    default_dimension_arrays,
    electrode_groups,
    electrode_intervals,
    well_geometry,
)
from bl2_trap.models import (  # noqa: E402
    BeamMode,
    BeamProfile,
    DimensionSource,
    EventSamplingMode,
    FieldMode,
    InitializationMode,
    LengthMode,
    MonteCarloCase,
    SimulationSettings,
    SourceDomainMode,
    TrajectoryMode,
    TrapConfiguration,
    TrapDefinition,
    TrapKind,
)
from bl2_trap.numerics import trapezoid  # noqa: E402
from bl2_trap.plotting import (  # noqa: E402
    beam_image_figure,
    beam_roi_figure,
    event_energy_histogram,
    event_radius_histogram,
    event_rz_figure,
    event_xy_density_figure,
    event_xy_figure,
    event_xyz_figure,
    magnetic_axis_figure,
    magnetic_components_figure,
    potential_surface_figure,
    radial_profile_figure,
    single_proton_energy_figure,
    single_proton_velocity_figure,
)
from bl2_trap.recoil import (  # noqa: E402
    build_dissertation_recoil_spectrum,
)
from bl2_trap.reference import (  # noqa: E402
    compare_mark_ii_with_nico_2005,
    load_outcomes,
    load_slosh_outcomes,
    validate_reported_corrections,
)
from bl2_trap.simulation import (  # noqa: E402
    SimulationContext,
    configuration_for_case,
    run_until_trapped,
    validate_case_configuration,
)
from bl2_trap.visualization3d import (  # noqa: E402
    animated_history_figure,
    animated_trap_scene_figure,
    field_line_bundle,
    trace_guiding_center_history,
    trap_scene_figure,
)

APP_VERSION = "1.3.1"
POTENTIAL_MODEL_REVISION = "literal_bertram_auto_verified_v7"
POTENTIAL_NUMERICS_SCHEMA = 5
VALIDATED_BERTRAM_MODES = 4_096
VALIDATED_BERTRAM_CHUNK = 128
PRESET_SCENARIO = "Validated preset"
CUSTOM_SCENARIO = "Custom scenario"
PRIVATE_BFIELD = ROOT / "data" / "restricted_inputs_not_bundled" / "bfield"
PRIVATE_BEAM = ROOT / "data" / "restricted_inputs_not_bundled" / "beam.npy"
SYNTHETIC_FIELD = ROOT / "data" / "public_demo" / "bfield"
SYNTHETIC_BEAM = ROOT / "data" / "public_demo" / "synthetic_beam.npy"
HOMEPAGE_HERO = ROOT / "assets" / "homepage" / "mark_ii_proton_trap_hero.png"
REFERENCE_TABLES_AVAILABLE = (
    ROOT / "src" / "bl2_trap" / "resources" / "reference_tables" / "mark_ii_outcomes.csv"
).exists()

st.set_page_config(
    page_title="Segmented Proton Trap Simulation Studio",
    page_icon="◈",
    layout="wide",
    initial_sidebar_state="expanded",
)

# The method note is a separate, bookmarkable reading surface.  It opens in a
# new browser tab and deliberately omits every simulation-workspace control.
_query_params = getattr(st, "query_params", {})
if callable(_query_params) or not hasattr(_query_params, "get"):
    _query_params = {}
if str(_query_params.get("article", "")) == "how-the-simulation-works":
    render_method_article(st, version=APP_VERSION)
    st.stop()


def _supports(function: Any, parameter: str) -> bool:
    try:
        return parameter in inspect.signature(function).parameters
    except (TypeError, ValueError):
        return False


def wide_image(image: object, *, caption: str | None = None) -> None:
    if _supports(st.image, "width"):
        st.image(image, caption=caption, width="stretch")
    elif _supports(st.image, "use_container_width"):
        st.image(image, caption=caption, use_container_width=True)
    elif _supports(st.image, "use_column_width"):
        st.image(image, caption=caption, use_column_width=True)
    else:
        st.image(image, caption=caption)


def wide_plot(
    figure: go.Figure,
    *,
    key: str | None = None,
    preserve_ranges: bool = False,
) -> None:
    existing_margin = figure.layout.margin
    figure.update_xaxes(automargin=True, tickfont=dict(size=12))
    figure.update_yaxes(automargin=True, tickfont=dict(size=12))
    figure.update_layout(
        template="plotly_white",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="#f8fafc",
        colorway=["#0d7680", "#d98a2b", "#3f5f91", "#8a5d9f", "#3f8f70"],
        font=dict(family="Inter, Avenir Next, Segoe UI, sans-serif", color="#17324d"),
        title=dict(font=dict(size=19, color="#102a43"), x=0.01),
        margin=dict(
            l=existing_margin.l if existing_margin.l is not None else 48,
            r=existing_margin.r if existing_margin.r is not None else 24,
            t=existing_margin.t if existing_margin.t is not None else 62,
            b=existing_margin.b if existing_margin.b is not None else 46,
        ),
        hoverlabel=dict(bgcolor="white", font_color="#17324d"),
    )
    if (
        bool(_ss().get("plot_autoscale", True))
        and not preserve_ranges
        and not figure.layout.yaxis.scaleanchor
    ):
        figure.update_xaxes(autorange=True)
        figure.update_yaxes(autorange=True)
        figure.update_scenes(
            xaxis_autorange=True,
            yaxis_autorange=True,
            zaxis_autorange=True,
        )
    kwargs: dict[str, Any] = {"key": key} if key else {}
    if _supports(st.plotly_chart, "width"):
        kwargs["width"] = "stretch"
    elif _supports(st.plotly_chart, "use_container_width"):
        kwargs["use_container_width"] = True
    if _supports(st.plotly_chart, "config"):
        kwargs["config"] = {
            "displayModeBar": True,
            "displaylogo": False,
            "responsive": True,
            "scrollZoom": True,
            "doubleClick": "reset+autosize",
            "modeBarButtonsToAdd": ["autoScale2d", "resetScale2d"],
        }
    st.plotly_chart(figure, **kwargs)


def selectable_image_plot(
    image: np.ndarray,
    *,
    key: str,
    title: str,
    saved_rectangles: list[tuple[int, int, int, int]] | None = None,
) -> list[tuple[int, int, int, int]]:
    """Display an image and return every cursor-selected pixel rectangle."""
    values = np.asarray(image, dtype=float)
    height, width = values.shape
    figure = go.Figure(
        go.Heatmap(
            z=values,
            x=np.arange(width),
            y=np.arange(height),
            colorscale="Viridis",
            colorbar=dict(title="intensity"),
            hovertemplate="x=%{x} px<br>y=%{y} px<br>value=%{z:.6g}<extra></extra>",
        )
    )
    figure.update_layout(
        title=title,
        dragmode="select",
        template="plotly_white",
        height=560,
        margin=dict(l=48, r=24, t=62, b=46),
    )
    figure.update_yaxes(autorange="reversed", scaleanchor="x", scaleratio=1)
    for index, (x0, x1, y0, y1) in enumerate(saved_rectangles or []):
        figure.add_shape(
            type="rect",
            x0=x0,
            x1=x1 - 1,
            y0=y0,
            y1=y1 - 1,
            line=dict(color="#46e0b8", width=2),
            fillcolor="rgba(70,224,184,0.06)",
        )
        figure.add_annotation(
            x=0.5 * (x0 + x1 - 1),
            y=0.5 * (y0 + y1 - 1),
            text=f"BG {index + 1}",
            showarrow=False,
            bgcolor="rgba(7,42,61,0.82)",
            borderpad=3,
            font=dict(color="white", size=12),
        )
    kwargs: dict[str, Any] = {"key": key}
    if _supports(st.plotly_chart, "width"):
        kwargs["width"] = "stretch"
    elif _supports(st.plotly_chart, "use_container_width"):
        kwargs["use_container_width"] = True
    if _supports(st.plotly_chart, "on_select"):
        kwargs["on_select"] = "rerun"
        kwargs["selection_mode"] = "box"
    event = st.plotly_chart(figure, **kwargs)
    selection = getattr(event, "selection", None)
    if selection is None and isinstance(event, dict):
        selection = event.get("selection")
    if selection is None:
        return []
    return selection_to_pixel_boxes(selection, width=width, height=height)


def wide_df(frame: pd.DataFrame, *, height: int | None = None) -> None:
    kwargs: dict[str, Any] = {}
    if height is not None:
        kwargs["height"] = height
    if _supports(st.dataframe, "width"):
        kwargs["width"] = "stretch"
    elif _supports(st.dataframe, "use_container_width"):
        kwargs["use_container_width"] = True
    if _supports(st.dataframe, "hide_index"):
        kwargs["hide_index"] = True
    if "value" in frame and frame["value"].dtype == object:
        frame = frame.copy()
        frame["value"] = frame["value"].map(str)
    st.dataframe(frame, **kwargs)


def sidebar_button(label: str, **kwargs: Any) -> bool:
    options = dict(kwargs)
    if _supports(st.sidebar.button, "width"):
        options["width"] = "stretch"
    elif _supports(st.sidebar.button, "use_container_width"):
        options["use_container_width"] = True
    return bool(st.sidebar.button(label, **options))


def rerun_app() -> None:
    rerun = getattr(st, "rerun", None) or getattr(st, "experimental_rerun", None)
    if rerun is not None:
        rerun()


@lru_cache(maxsize=8)
def _cached_tiff_frames(
    payload: bytes,
) -> tuple[tuple[np.ndarray, ...], tuple[dict[str, object], ...]]:
    frames, metadata = load_tiff_frames(io.BytesIO(payload))
    return tuple(frames), tuple(metadata)


def wide_data_editor(data: Any, **kwargs: Any) -> Any:
    options = dict(kwargs)
    if _supports(st.data_editor, "width"):
        options["width"] = "stretch"
    elif _supports(st.data_editor, "use_container_width"):
        options["use_container_width"] = True
    if not _supports(st.data_editor, "hide_index"):
        options.pop("hide_index", None)
    return st.data_editor(data, **options)


def compatible_multiselect(
    label: str,
    options: list[Any],
    *,
    default: list[Any] | None = None,
    max_selections: int | None = None,
    **kwargs: Any,
) -> list[Any]:
    call_kwargs = dict(kwargs)
    call_kwargs["default"] = list(default or [])
    if max_selections is not None and _supports(st.multiselect, "max_selections"):
        call_kwargs["max_selections"] = max_selections
    selected = list(st.multiselect(label, options, **call_kwargs))
    if max_selections is not None and len(selected) > max_selections:
        st.warning(
            f"Showing only the first {max_selections} selections because this Streamlit version does not enforce max_selections."
        )
        selected = selected[:max_selections]
    return selected


def _cache_resource(*args: Any, **kwargs: Any):
    decorator = getattr(st, "cache_resource", None)
    if decorator is None:
        return lambda fn: fn
    return decorator(*args, **kwargs)


@_cache_resource(show_spinner=False)
def _load_field_from_directory(path: str, content_sha256: str) -> MagneticField:
    del content_sha256
    return MagneticField.from_directory(path)


@_cache_resource(show_spinner=False)
def _load_field_from_file(path: str, content_sha256: str) -> MagneticField:
    del content_sha256
    return MagneticField.from_file(path)


@_cache_resource(show_spinner=False)
def _load_field_from_uploads(
    files: tuple[tuple[str, bytes], ...],
) -> MagneticField:
    return MagneticField.from_rows(load_bfield_upload_rows(files))


@_cache_resource(show_spinner=False)
def _chapter5_recoil_spectrum_cached():
    """Build the production Nachtmann grid once per application process."""
    return build_dissertation_recoil_spectrum()


@_cache_resource(show_spinner=False)
def _build_potential_cached(
    model_revision: str,
    kind: str,
    total_electrodes: int,
    door_electrodes: int,
    electrode_length_mm: float,
    separation_mm: float,
    inner_radius_mm: float,
    downstream_edge_mm: float,
    voltage_v: float,
    central_electrodes: int,
    door_start_electrode: int,
    electrode_lengths: tuple[float, ...] | None,
    separations: tuple[float, ...] | None,
    radius_step_mm: float,
    z_step_mm: float,
    z_min_mm: float,
    z_max_mm: float,
    max_radius_mm: float,
    bertram_series_modes: int,
    bertram_chunk_size: int,
) -> ElectrostaticPotential:
    del model_revision  # cache-key-only schema marker
    definition = TrapDefinition(
        kind=TrapKind(kind),
        total_electrodes=total_electrodes,
        door_electrodes=door_electrodes,
        electrode_length_mm=electrode_length_mm,
        separation_mm=separation_mm,
        inner_radius_mm=inner_radius_mm,
        downstream_edge_mm=downstream_edge_mm,
        applied_voltage_v=voltage_v,
    )
    configuration = TrapConfiguration(
        definition,
        central_electrodes=central_electrodes,
        door_start_electrode=door_start_electrode,
        electrode_lengths_mm=electrode_lengths,
        separations_mm=separations,
    )
    well = well_geometry(configuration)
    return ElectrostaticPotential.build(
        well,
        definition.inner_radius_mm,
        voltage_v=definition.applied_voltage_v,
        radius_step_mm=radius_step_mm,
        z_step_mm=z_step_mm,
        z_min_mm=z_min_mm,
        z_max_mm=z_max_mm,
        max_radius_mm=max_radius_mm,
        settings=BertramSeriesSettings(
            n_modes=bertram_series_modes,
            chunk_size=bertram_chunk_size,
        ),
    )


# -----------------------------------------------------------------------------
# Visual design
# -----------------------------------------------------------------------------
st.markdown(
    """
<style>
:root {
  --navy:#102a43; --ink:#17324d; --teal:#0d7680; --gold:#d98a2b;
  --muted:#627589; --line:rgba(25,57,78,.12); --card:rgba(255,255,255,.96);
}
[data-testid="stAppViewContainer"] {
  background:
    radial-gradient(circle at 7% 0%, rgba(13,118,128,.08), transparent 24%),
    radial-gradient(circle at 94% 2%, rgba(217,138,43,.07), transparent 23%),
    linear-gradient(145deg,#f8fafc 0%,#f1f5f8 52%,#fbfcfd 100%);
}
[data-testid="stSidebar"] { background:linear-gradient(180deg,#122c43,#173b52); border-right:1px solid rgba(255,255,255,.08); }
[data-testid="stSidebar"] * { color:#edf6f8; }
[data-testid="stSidebar"] [data-baseweb="select"] > div,
[data-testid="stSidebar"] input,
[data-testid="stSidebar"] textarea { background:#f9fbfc; color:#17324d; }
[data-testid="stSidebar"] [data-baseweb="select"] *,
[data-testid="stSidebar"] [data-baseweb="input"] *,
[data-testid="stSidebar"] [data-baseweb="base-input"] *,
[data-testid="stSidebar"] input:disabled,
[data-testid="stSidebar"] textarea:disabled {
  color:#17324d !important; -webkit-text-fill-color:#17324d !important; opacity:1 !important;
}
[data-testid="stSidebar"] [data-testid="stNumberInputStepDown"],
[data-testid="stSidebar"] [data-testid="stNumberInputStepUp"] {
  background:#dce8ee !important; color:#17324d !important; opacity:1 !important;
  border-left:1px solid rgba(23,50,77,.10);
}
[data-testid="stSidebar"] [data-testid="stNumberInputStepDown"] svg,
[data-testid="stSidebar"] [data-testid="stNumberInputStepUp"] svg {
  color:#17324d !important; fill:#17324d !important; stroke:#17324d !important; opacity:1 !important;
}
[data-testid="stSidebar"] [data-testid="stExpander"] { border-color:rgba(255,255,255,.15); background:rgba(255,255,255,.035); }
[data-testid="stSidebar"] [data-testid="stExpander"] details > summary {
  background:linear-gradient(135deg,#0b6673,#164f68) !important;
  border:1px solid rgba(255,255,255,.24) !important;
  border-radius:10px !important; min-height:3.15rem; padding:.25rem .75rem;
}
[data-testid="stSidebar"] [data-testid="stExpander"] details > summary *,
[data-testid="stSidebar"] [data-testid="stExpander"] details > summary svg {
  color:#ffffff !important; fill:#ffffff !important; stroke:#ffffff !important;
  -webkit-text-fill-color:#ffffff !important; opacity:1 !important;
}
[data-testid="stSidebar"] [data-testid="stFileUploader"] section {
  background:#f7fafc !important; border:1px dashed #88a9b9 !important;
}
[data-testid="stSidebar"] [data-testid="stFileUploader"] section *,
[data-testid="stSidebar"] [data-testid="stFileUploaderFile"] *,
[data-testid="stSidebar"] [data-testid="stFileUploaderFileName"],
[data-testid="stSidebar"] [data-testid="stFileUploaderFileName"] * {
  color:#17324d !important; -webkit-text-fill-color:#17324d !important; opacity:1 !important;
}
[data-testid="stSidebar"] [data-testid="stFileUploaderFile"] {
  background:#e7f0f4 !important; border:1px solid #c6d8e1 !important; border-radius:9px;
}
[data-testid="stSidebar"] [data-baseweb="select"] > div { min-height:3rem; }
[data-testid="stSidebar"] [data-baseweb="select"] div {
  text-overflow:ellipsis; overflow:hidden; white-space:nowrap;
}
[data-testid="stSidebar"] .stButton > button,
[data-testid="stSidebar"] .stDownloadButton > button {
  width:100%; background:#e7f0f4; color:#17324d !important;
  border:1px solid #b8cbd5; box-shadow:none; opacity:1 !important;
}
[data-testid="stSidebar"] .stButton > button p,
[data-testid="stSidebar"] .stDownloadButton > button p { color:#17324d !important; opacity:1 !important; }
[data-testid="stSidebar"] .stButton > button:disabled,
[data-testid="stSidebar"] .stDownloadButton > button:disabled {
  background:#d9e5eb !important; color:#35556b !important; border-color:#aabfc9 !important;
  opacity:1 !important;
}
[data-testid="stSidebar"] .stButton > button:disabled p,
[data-testid="stSidebar"] .stDownloadButton > button:disabled p {
  color:#35556b !important; opacity:1 !important;
}
[data-testid="stSidebar"] .stButton > button[kind="primary"] {
  background:#0d7680 !important; border-color:#42a6ad !important; color:#ffffff !important;
}
[data-testid="stSidebar"] [data-testid="baseButton-primary"] {
  background:#0d7680 !important; border-color:#42a6ad !important; color:#ffffff !important;
}
[data-testid="stSidebar"] [data-testid="baseButton-primary"] * {
  color:#ffffff !important; -webkit-text-fill-color:#ffffff !important; opacity:1 !important;
}
[data-testid="stSidebar"] .stButton > button[kind="primary"] p {
  color:#ffffff !important;
}
[data-testid="stSidebar"] .stButton > button:hover,
[data-testid="stSidebar"] .stDownloadButton > button:hover {
  background:#f8fcfd; color:#12334a !important; border-color:#f8fcfd;
}
[data-testid="stSidebar"] .stButton > button:hover p,
[data-testid="stSidebar"] .stDownloadButton > button:hover p { color:#12334a !important; }
.method-link {display:block; margin:.75rem 0 1rem; padding:.72rem .82rem; border-radius:11px;
  background:#0d7680; color:#ffffff !important; text-decoration:none; font-weight:750;
  border:1px solid #42a6ad; text-align:center;}
.method-link:hover {background:#095f68; color:#ffffff !important;}
.block-container { max-width: 1680px; padding-top: 3.75rem; padding-bottom: 3rem; }
h1,h2,h3 { color:var(--navy); letter-spacing:-.02em; }
.hero {
  border:1px solid var(--line); border-radius:20px; padding:1.65rem 1.85rem 1.5rem;
  background:linear-gradient(128deg,#ffffff 0%,#f4fbfb 72%,#fff8ee 100%);
  box-shadow:0 18px 48px rgba(28,62,83,.08); margin-bottom:1rem;
}
.hero-kicker { font-size:.78rem; font-weight:800; letter-spacing:.09em; text-transform:uppercase; color:var(--teal); }
.hero h1 { margin:.2rem 0 .35rem; font-size:2.35rem; }
.hero p { color:#4e6477; margin:0; max-width:1100px; font-size:1.02rem; }
.card {
  border:1px solid var(--line); border-radius:18px; padding:1rem 1.05rem;
  background:var(--card); box-shadow:0 8px 24px rgba(28,62,83,.055); margin-bottom:.75rem;
}
.step { display:inline-block; padding:.18rem .52rem; border-radius:999px; background:rgba(13,118,128,.10); color:#0a6570; font-weight:750; font-size:.76rem; }
.ok { color:#087f5b; font-weight:700; } .warn { color:#a25b00; font-weight:700; }
.small { font-size:.86rem; color:var(--muted); }
.selection-note { margin:.18rem 0 .55rem; padding:.48rem .62rem; border-radius:9px;
  background:rgba(13,118,128,.16); border:1px solid rgba(112,211,220,.28);
  color:#f4fbfc !important; font-size:.82rem; line-height:1.35; }
.selection-note strong { color:#ffffff !important; }
[data-testid="stMetric"] { background:rgba(255,255,255,.92); border:1px solid var(--line); border-radius:14px; padding:.72rem .88rem; box-shadow:0 5px 16px rgba(28,62,83,.04); min-width:0; }
[data-testid="stMetricLabel"] p { font-size:.82rem !important; line-height:1.25 !important; white-space:normal !important; overflow:visible !important; text-overflow:clip !important; }
[data-testid="stMetricValue"] { font-size:1.65rem !important; line-height:1.15 !important; white-space:normal !important; overflow:visible !important; text-overflow:clip !important; }
.stButton > button { border-radius:11px; font-weight:700; color:#12334a; border:1px solid rgba(8,127,140,.30); }
.stButton > button p { color:inherit; opacity:1; }
.stButton > button[kind="primary"], [data-testid="baseButton-primary"] {
  background:#0d7680 !important; border-color:#0a6570 !important;
  color:#ffffff !important; -webkit-text-fill-color:#ffffff !important;
}
.stButton > button[kind="primary"] *, [data-testid="baseButton-primary"] * {
  color:#ffffff !important; -webkit-text-fill-color:#ffffff !important; opacity:1 !important;
}
.stButton > button:disabled, [data-testid="baseButton-primary"]:disabled {
  background:#aac5cc !important; border-color:#8aabb4 !important;
  color:#24485d !important; -webkit-text-fill-color:#24485d !important; opacity:1 !important;
}
.stDownloadButton > button { border-radius:11px; font-weight:700; color:#12334a; }
.stDownloadButton > button p { color:inherit; opacity:1; }
hr { border-color:var(--line); }
</style>
""",
    unsafe_allow_html=True,
)

st.markdown(
    f"""
<style>
.lab {{border-left:5px solid #078b83;padding:.2rem 1rem;margin-bottom:.65rem}}
.lab > span {{font-size:.77rem;color:#096a6c;font-weight:700;letter-spacing:.12em}}
.lab h1 {{font-size:clamp(1.45rem,2.6vw,2.2rem);margin:0;padding:.2rem 0;color:#122f47;letter-spacing:-.04em}}
[data-testid="stMetric"] {{background:#fff;padding:14px;border-radius:10px;border:1px solid #dce6ea}}
[data-testid="stMetricValue"] {{font-size:1.52rem}}
</style>
<div class="lab"><span>SIMULATION STUDIO &nbsp; / &nbsp; {APP_VERSION}</span><div style="font-size:clamp(1.6rem,2.6vw,2.3rem);font-weight:700;letter-spacing:-.035em;color:#142f47">Proton trap nonlinearity</div></div>
""",
    unsafe_allow_html=True,
)


# -----------------------------------------------------------------------------
# Session defaults and editable geometry
# -----------------------------------------------------------------------------
_FALLBACK_STATE: dict[str, Any] = {}
NOMINAL_DIMENSION_OPTION = "Use individual nominal electrode gap/lengths"
MEASURED_DIMENSION_OPTION = "Use individual measured electrode gap/lengths"
SCENARIO_FIELD_OPTION = "Follow scenario field mode"
CALCULATED_FIELD_OPTION = "Use selected calculated-field dataset"
UNIFORM_FIELD_OPTION = "Use uniform axial field"


def choose_run_seed() -> None:
    """Streamlit calls this before rebuilding widgets and computing the cache key."""
    state = st.session_state
    if state.get("random_seed_mode", False):
        previous = int(state.get("seed", 711))
        state["seed"] = 1 + (previous + secrets.randbelow(999_999_999)) % 1_000_000_000


def _ss() -> Any:
    state = getattr(st, "session_state", None)
    if state is None or callable(state):
        return _FALLBACK_STATE
    return state


def _init_state() -> None:
    state = _ss()
    previous_potential_schema = state.get("potential_numerics_schema")
    defaults = {
        "geom_kind": TrapKind.MARK_II.value,
        "geom_total": MARK_II.total_electrodes,
        "geom_dm": MARK_II.door_electrodes,
        "geom_length": MARK_II.electrode_length_mm,
        "geom_spacing": MARK_II.separation_mm,
        "geom_radius": MARK_II.inner_radius_mm,
        "geom_downstream": MARK_II.downstream_edge_mm,
        "geom_voltage": MARK_II.applied_voltage_v,
        "central": 3,
        "door_start": 1,
        "geometry_dimension_mode": NOMINAL_DIMENSION_OPTION,
        "potential_radius_step": 0.50,
        "potential_z_step": 1.00,
        "potential_max_radius": min(12.0, MARK_II.inner_radius_mm - 0.01),
        "show_advanced_potential": False,
        "potential_numerics_schema": POTENTIAL_NUMERICS_SCHEMA,
        "bertram_series_modes": VALIDATED_BERTRAM_MODES,
        "bertram_chunk_size": VALIDATED_BERTRAM_CHUNK,
        "sim_z_min": 0.0,
        "sim_z_max": 400.0,
        "uniform_field_strength": 4.57,
        "calculated_field_source": "Synthetic demonstration field (bundled)",
        "simulation_field_choice": SCENARIO_FIELD_OPTION,
        "last_calculated_field_source": None,
        "beam_source_label": "Synthetic demonstration beam (bundled)",
        "pixel_size_mm": 0.2,
        "use_tiff_pixel_calibration": True,
        "beam_crop_mode": "Use full loaded array",
        "beam_crop_half_width": 80,
        "beam_manual_crop": "0,160,0,160",
        "beam_tiff_frame_index": 0,
        "beam_detected_region_index": 0,
        "beam_interactive_crop": None,
        "beam_selected_crop_box": None,
        "beam_selected_background_box": None,
        "beam_selected_background_boxes": [],
        "beam_roi_editor_revision": 0,
        "beam_selection_revision": 0,
        "intensity_transform": "raw",
        "centroid_method": "gaussian",
        "probability_convention": "legacy_intensity",
        "source_radial_axis": False,
        "background_mode": "ROI planar fit",
        "manual_background": 0.0,
        "recipe_mode": PRESET_SCENARIO,
        "case_id": 1,
        "manual_field_mode": FieldMode.CALCULATED.value,
        "manual_beam_mode": BeamMode.PROFILE.value,
        "manual_divergent": True,
        "manual_length_mode": LengthMode.UNIFORM.value,
        "event_sampling_mode": EventSamplingMode.THESIS_VALIDATED.value,
        "trajectory_mode": TrajectoryMode.CHAPTER5_RK4.value,
        "strict_source_quirks": False,
        "source_domain_mode": SourceDomainMode.STRICT.value,
        "init_mode": InitializationMode.THESIS_LEGACY.value,
        "divergence_upstream_radius": 3.31,
        "divergence_downstream_radius": 6.93,
        "divergence_baseline": 1700.0,
        "use_manual_divergence": True,
        "use_small_angle": False,
        "beam_plane": 400.0,
        "beam_radius_limit": 0.0,
        "manual_divergence_value": 0.0021,
        "rk_multiplier": 5.0,
        "field_line_step": 0.2,
        "max_field_steps": 100000,
        "allow_spatial_completion": False,
        "n_vertices": 2000,
        "seed": 711,
        "same_seed_scan": False,
        "production_stopping_rule": True,
        "target_trapped": 5000,
        "production_batch_size": 50000,
        "write_complete_event_archive": True,
        "kmax_sensitivity_input": 1.485,
        "kmax_sensitivity_rows": [],
        "plot_autoscale": True,
        "last_detailed": None,
        "last_run_configuration": None,
        "last_run_case": None,
        "last_run_profile": None,
        "last_run_settings": None,
        "last_scan": None,
        "last_slosh_scan": None,
        "result_history": [],
        "simulation_result_cache": {},
        "digital_twin_cache": {},
    }
    for key, value in defaults.items():
        if key not in state:
            state[key] = value
    if previous_potential_schema not in {None, POTENTIAL_NUMERICS_SCHEMA}:
        state["bertram_series_modes"] = VALIDATED_BERTRAM_MODES
        state["bertram_chunk_size"] = VALIDATED_BERTRAM_CHUNK
        state["potential_max_radius"] = min(
            12.0, float(state.get("geom_radius", MARK_II.inner_radius_mm)) - 0.01
        )
        state["potential_numerics_schema"] = POTENTIAL_NUMERICS_SCHEMA


_init_state()


def _apply_preset(definition: TrapDefinition) -> None:
    state = _ss()
    state["geom_kind"] = definition.kind.value
    state["geom_total"] = definition.total_electrodes
    state["geom_dm"] = definition.door_electrodes
    state["geom_length"] = definition.electrode_length_mm
    state["geom_spacing"] = definition.separation_mm
    state["geom_radius"] = definition.inner_radius_mm
    state["geom_downstream"] = definition.downstream_edge_mm
    state["geom_voltage"] = definition.applied_voltage_v
    state["potential_max_radius"] = min(12.0, definition.inner_radius_mm - 0.01)
    state["central"] = 3 if definition.kind is TrapKind.MARK_II else 2
    state["door_start"] = 1
    state["case_id"] = 1
    state["geometry_dimension_mode"] = NOMINAL_DIMENSION_OPTION
    state["imported_electrode_lengths"] = None
    state["imported_separations"] = None
    state["last_detailed"] = None
    state["last_scan"] = None
    state["last_slosh_scan"] = None
    for key in ("geometry_editor", "potential_curve_radii", "slosh_positions", "beam_check"):
        if key in state:
            del state[key]


def _on_geometry_family_change() -> None:
    """Apply the complete documented preset as soon as the family changes."""
    selected = TrapKind(_ss()["geom_kind"])
    _apply_preset(MARK_II if selected is TrapKind.MARK_II else MARK_III)


def _on_dimension_mode_change() -> None:
    state = _ss()
    if "geometry_editor" in state:
        del state["geometry_editor"]


def _apply_configuration_payload(payload: dict[str, Any]) -> None:
    """Apply a downloaded run configuration to editable widget state."""
    _ss()["random_seed_mode"] = False

    geometry = object_section(payload, "geometry")
    recipe = object_section(payload, "recipe")
    recipe = dict(recipe)
    imported_recipe_mode = recipe.get("mode")
    if imported_recipe_mode in {"Dissertation case", "Preset scenario", PRESET_SCENARIO}:
        recipe["mode"] = PRESET_SCENARIO
    elif imported_recipe_mode in {"Custom settings", CUSTOM_SCENARIO}:
        recipe["mode"] = CUSTOM_SCENARIO
    simulation = object_section(payload, "simulation")
    sources = object_section(payload, "data_sources")
    numerics = object_section(payload, "potential_numerics")
    divergence = object_section(payload, "beam_divergence")
    scan_settings = object_section(payload, "scan_settings")
    state = _ss()
    geometry_map = {
        "kind": "geom_kind",
        "total_electrodes": "geom_total",
        "door_electrodes": "geom_dm",
        "electrode_length_mm": "geom_length",
        "separation_mm": "geom_spacing",
        "inner_radius_mm": "geom_radius",
        "downstream_edge_mm": "geom_downstream",
        "applied_voltage_v": "geom_voltage",
        "central_electrodes": "central",
        "door_start_electrode": "door_start",
    }
    for source_key, state_key in geometry_map.items():
        if source_key in geometry and geometry[source_key] is not None:
            state[state_key] = geometry[source_key]
    lengths = geometry.get("electrode_lengths_mm")
    gaps = geometry.get("separations_mm")
    source = str(geometry.get("dimension_source", ""))
    state["geometry_dimension_mode"] = (
        MEASURED_DIMENSION_OPTION
        if source in {DimensionSource.PUBLISHED_MEASURED.value, DimensionSource.USER_SUPPLIED.value}
        or (not source and (lengths is not None or gaps is not None))
        else NOMINAL_DIMENSION_OPTION
    )
    state["imported_electrode_lengths"] = lengths if source != "nominal" else None
    state["imported_separations"] = gaps if source != "nominal" else None
    if "geometry_editor" in state:
        del state["geometry_editor"]

    direct_maps = [
        (
            recipe,
            {
                "mode": "recipe_mode",
                "case_id": "case_id",
                "field_selection": "simulation_field_choice",
            },
        ),
        (
            simulation,
            {
                "event_sampling_mode": "event_sampling_mode",
                "source_domain_mode": "source_domain_mode",
                "trajectory_mode": "trajectory_mode",
                "initialization_mode": "init_mode",
                "strict_source_quirks": "strict_source_quirks",
                "time_step_cyclotron_multiplier": "rk_multiplier",
                "field_line_step_mm": "field_line_step",
                "max_field_steps": "max_field_steps",
                "allow_spatial_completion": "allow_spatial_completion",
                "n_vertices": "n_vertices",
                "seed": "seed",
                "z_min_mm": "sim_z_min",
                "z_max_mm": "sim_z_max",
            },
        ),
        (
            sources,
            {
                "calculated_field": "calculated_field_source",
                "uniform_field_strength_T": "uniform_field_strength",
                "beam": "beam_source_label",
                "pixel_size_mm": "pixel_size_mm",
                "intensity_transform": "intensity_transform",
                "centroid_method": "centroid_method",
                "probability_convention": "probability_convention",
                "background_mode": "background_mode",
                "manual_background": "manual_background",
                "historical_radial_axis": "source_radial_axis",
                "beam_crop_mode": "beam_crop_mode",
                "beam_crop_half_width": "beam_crop_half_width",
                "beam_manual_crop": "beam_manual_crop",
                "beam_tiff_frame_index": "beam_tiff_frame_index",
                "beam_detected_region_index": "beam_detected_region_index",
                "beam_interactive_crop": "beam_interactive_crop",
            },
        ),
        (
            numerics,
            {
                "radius_step_mm": "potential_radius_step",
                "z_step_mm": "potential_z_step",
                "max_radius_mm": "potential_max_radius",
                "bertram_series_modes": "bertram_series_modes",
                "bertram_chunk_size": "bertram_chunk_size",
            },
        ),
        (
            divergence,
            {
                "upstream_radius_mm": "divergence_upstream_radius",
                "downstream_radius_mm": "divergence_downstream_radius",
                "baseline_mm": "divergence_baseline",
                "manual_override": "use_manual_divergence",
                "angle_rad": "manual_divergence_value",
            },
        ),
        (scan_settings, {"same_seed_across_configurations": "same_seed_scan"}),
        (
            object_section(payload, "execution"),
            {
                "production_batch_size": "production_batch_size",
                "production_stopping_rule": "production_stopping_rule",
                "target_trapped": "target_trapped",
                "complete_event_archive": "write_complete_event_archive",
            },
        ),
    ]
    # Files through 1.2.0 used the small-angle formula whenever the radii supplied the angle.
    state["use_small_angle"] = bool(divergence.get("small_angle", True))
    state["beam_radius_limit"] = float(sources.get("radius_limit_mm", 0.0))
    state["beam_plane"] = float(simulation.get("reference_z_upstream_mm", 400.0))
    for section_values, mapping in direct_maps:
        state.update(non_null_widget_updates(section_values, mapping))
    if "typed_angle_rad" in divergence:
        state["manual_divergence_value"] = float(divergence["typed_angle_rad"])
    state["last_calculated_field_source"] = state["calculated_field_source"]
    state["pending_regions"] = (
        sources.get("beam_sha256"),
        sources.get("background_roi_shape"),
        sources.get("background_rois_px"),
    )
    # Normal use is locked to the validated production path.
    # Older configuration files cannot silently re-enable exploratory engines.
    state["event_sampling_mode"] = EventSamplingMode.THESIS_VALIDATED.value
    state["trajectory_mode"] = TrajectoryMode.CHAPTER5_RK4.value
    state["init_mode"] = InitializationMode.THESIS_LEGACY.value
    state["strict_source_quirks"] = False
    state["centroid_method"] = "gaussian"
    if state["probability_convention"] not in {"legacy_intensity", "area_weighted"}:
        raise ValueError("Unknown radial probability convention")
    state["source_radial_axis"] = False
    state["allow_spatial_completion"] = False
    if numerics:
        state["show_advanced_potential"] = True
    if sources.get("background_rois_px") is not None:
        state["beam_roi_rectangles"] = [
            tuple(int(value) for value in rectangle) for rectangle in sources["background_rois_px"]
        ]
        if sources.get("background_roi_shape") is not None:
            state["beam_roi_shape"] = tuple(sources["background_roi_shape"])
        state["beam_roi_editor_revision"] = int(state.get("beam_roi_editor_revision", 0) or 0) + 1
    if recipe.get("mode") == CUSTOM_SCENARIO:
        state["manual_field_mode"] = recipe.get("field_mode", state["manual_field_mode"])
        state["manual_beam_mode"] = recipe.get("beam_mode", state["manual_beam_mode"])
        state["manual_divergent"] = recipe.get("divergent_beam", state["manual_divergent"])
        state["manual_length_mode"] = recipe.get("length_mode", state["manual_length_mode"])
    state["last_detailed"] = None
    state["last_scan"] = None
    state["last_slosh_scan"] = None


page = st.sidebar.radio(
    "Workspace",
    [
        "Overview",
        "Electrostatic potential",
        "Magnetic field",
        "Beam laboratory",
        "Recoil spectrum",
        "Monte Carlo",
        "3-D trap scene",
        "Scans & corrections",
        "Rate ratios",
        "Setup & diagnostics",
    ],
)
st.sidebar.markdown(
    '<a class="method-link" href="?article=how-the-simulation-works" target="_blank" '
    'rel="noopener noreferrer">Methods and equations</a>',
    unsafe_allow_html=True,
)

st.sidebar.markdown("### Run settings")
if sidebar_button(
    "Reset workspace",
    type="primary",
    help="Clear editable controls, cached event results, beam ROIs, and scan results; then restore documented defaults.",
):
    for key in list(_ss().keys()):
        if key != "result_history":
            del _ss()[key]
    rerun_app()
st.sidebar.checkbox(
    "Autoscale plots on redraw",
    key="plot_autoscale",
    help=(
        "Every plot also includes an Autoscale or Reset control in its visible Plotly toolbar. "
        "Double-clicking a 2-D plot restores its full data range."
    ),
)

with st.sidebar.expander("Load / save run configuration", expanded=False):
    uploaded_configuration = st.file_uploader(
        "Configuration JSON",
        type=["json"],
        key="configuration_upload",
        help="Load a configuration previously downloaded from this application.",
    )
    if st.button(
        "Apply configuration", key="apply_configuration", disabled=uploaded_configuration is None
    ):
        try:
            parsed = json.loads(uploaded_configuration.getvalue().decode("utf-8"))
            if not isinstance(parsed, dict):
                raise ValueError("top-level JSON value must be an object")
            requested = object_section(parsed, "data_sources")
            if requested.get("beam", "").startswith("Private") and not PRIVATE_BEAM.is_file():
                raise ValueError(
                    "This configuration requires a different installation with the original beam."
                )
            if (
                requested.get("calculated_field", "").startswith("Private")
                and not PRIVATE_BFIELD.is_dir()
            ):
                raise ValueError("The original field map is unavailable here.")
            _apply_configuration_payload(parsed)
            rerun_app()
        except (UnicodeDecodeError, json.JSONDecodeError, TypeError, ValueError) as exc:
            st.error(f"Configuration could not be loaded: {exc}")

with st.sidebar.expander("Nico 2005 | Mark II dimensions"):
    published_lengths, published_gaps = default_dimension_arrays(
        MARK_II, DimensionSource.PUBLISHED_MEASURED
    )
    published_table = pd.DataFrame(
        {
            "Electrode": range(1, 17),
            "Length (mm)": published_lengths,
            "Next spacer (mm)": [*published_gaps, None],
        }
    )
    st.caption(
        "Table I. Measurement uncertainty is 0.005 mm. Electrode 1 is upstream. The last electrode has no following spacer. Viewing this table leaves the active geometry unchanged."
    )
    st.dataframe(published_table, hide_index=True, height=330)
    st.download_button(
        "Save measured dimensions",
        published_table.to_csv(index=False, float_format="%.3f"),
        "Nico2005.csv",
        "text/csv",
    )

with st.sidebar.expander("1 · Trap geometry", expanded=False):
    state = _ss()
    kind_value = st.selectbox(
        "Trap geometry preset",
        [TrapKind.MARK_II.value, TrapKind.MARK_III.value],
        format_func=lambda x: TrapKind(x).label,
        key="geom_kind",
        on_change=_on_geometry_family_change,
        help=(
            "Changing the trap applies its complete documented geometry immediately. "
            "You may then edit any value for a controlled sensitivity study."
        ),
    )
    total_electrodes = int(
        st.number_input("Total electrodes", min_value=3, max_value=64, step=1, key="geom_total")
    )
    door_electrodes = int(
        st.number_input(
            "Door / mirror electrodes per end", min_value=1, max_value=16, step=1, key="geom_dm"
        )
    )
    electrode_length = float(
        st.number_input(
            "Nominal electrode length (mm)",
            min_value=0.01,
            step=0.1,
            format="%.6f",
            key="geom_length",
        )
    )
    separation = float(
        st.number_input(
            "Nominal separation / gap (mm)",
            min_value=0.0,
            step=0.1,
            format="%.6f",
            key="geom_spacing",
        )
    )
    inner_radius = float(
        st.number_input(
            "Inner electrode radius (mm)", min_value=0.1, step=0.1, format="%.6f", key="geom_radius"
        )
    )
    downstream_edge = float(
        st.number_input(
            "Downstream edge of last electrode, magnet z (mm)",
            step=0.1,
            format="%.6f",
            key="geom_downstream",
        )
    )
    well_voltage = float(
        st.number_input("Door / mirror voltage (V)", min_value=0.0, step=10.0, key="geom_voltage")
    )

    # A longer central section must never push the door upstream.
    available = max(1, total_electrodes - 2 * door_electrodes)
    if state["door_start"] > available:
        st.warning(
            "The new electrode layout cannot contain the old door. Resetting to electrode 1."
        )
        state["door_start"] = 1
    door_start = int(
        st.number_input(
            "Starting electrode of door",
            min_value=1,
            max_value=available,
            step=1,
            key="door_start",
            help="Leave at 1 for a standard length scan. A position scan translates both ends.",
        )
    )
    max_central_allowed = available - door_start + 1
    if state["central"] > max_central_allowed:
        st.warning(f"Only {max_central_allowed} center electrodes fit with this door.")
        state["central"] = max_central_allowed
    central = int(
        st.number_input(
            "Central grounded electrodes",
            min_value=1,
            max_value=max_central_allowed,
            step=1,
            key="central",
        )
    )

    dimension_option = st.radio(
        "Electrode and spacer dimensions",
        [NOMINAL_DIMENSION_OPTION, MEASURED_DIMENSION_OPTION],
        key="geometry_dimension_mode",
        on_change=_on_dimension_mode_change,
        help=(
            "Nominal mode uses the trap-specific values for every element. Measured mode loads "
            "the published Mark II table or an editable Mark III placeholder table."
        ),
    )
    selected_kind = TrapKind(kind_value)
    nominal_lengths = (electrode_length,) * total_electrodes
    nominal_gaps = (separation,) * max(total_electrodes - 1, 0)
    imported_lengths = state.get("imported_electrode_lengths")
    imported_gaps = state.get("imported_separations")
    if dimension_option == NOMINAL_DIMENSION_OPTION:
        electrode_lengths_tuple, separations_tuple = nominal_lengths, nominal_gaps
        dimension_source = DimensionSource.NOMINAL
        st.caption(
            f"{selected_kind.label} nominal table: "
            f"{electrode_length:.6g} mm per electrode and {separation:.6g} mm per spacer."
        )
    else:
        published_mark_ii = (
            selected_kind is TrapKind.MARK_II and total_electrodes == MARK_II.total_electrodes
        )
        if imported_lengths is not None and len(imported_lengths) == total_electrodes:
            lengths_default = tuple(float(v) for v in imported_lengths)
        elif published_mark_ii:
            lengths_default, _ = default_dimension_arrays(
                MARK_II, DimensionSource.PUBLISHED_MEASURED
            )
        else:
            lengths_default = nominal_lengths
        if imported_gaps is not None and len(imported_gaps) == max(total_electrodes - 1, 0):
            gaps_default = tuple(float(v) for v in imported_gaps)
        elif published_mark_ii:
            _, gaps_default = default_dimension_arrays(MARK_II, DimensionSource.PUBLISHED_MEASURED)
        else:
            gaps_default = nominal_gaps
        if published_mark_ii:
            st.caption(
                "Prefilled with the published Mark II coordinate-measuring-machine values "
                "from Nico et al., Phys. Rev. C 71, 055502 (2005)."
            )
        else:
            st.warning(
                "Mark III individual measurements are unavailable. The table starts from "
                "nominal placeholders; replace them with authorized values before making a "
                "measured-geometry claim."
            )
        geometry_frame = pd.DataFrame(
            {
                "electrode": np.arange(1, total_electrodes + 1),
                "length_mm": np.asarray(lengths_default, dtype=float),
                "gap_after_mm": np.r_[np.asarray(gaps_default, dtype=float), np.nan],
            }
        )
        edited = wide_data_editor(
            geometry_frame,
            hide_index=True,
            key="geometry_editor",
            disabled=["electrode"],
        )
        electrode_lengths_tuple = tuple(float(v) for v in edited["length_mm"].to_numpy())
        separations_tuple = tuple(float(v) for v in edited["gap_after_mm"].iloc[:-1].to_numpy())
        published_lengths, published_gaps = default_dimension_arrays(
            MARK_II, DimensionSource.PUBLISHED_MEASURED
        )
        matches_published_mark_ii = (
            published_mark_ii
            and np.array_equal(np.asarray(electrode_lengths_tuple), np.asarray(published_lengths))
            and np.array_equal(np.asarray(separations_tuple), np.asarray(published_gaps))
        )
        dimension_source = (
            DimensionSource.PUBLISHED_MEASURED
            if matches_published_mark_ii
            else DimensionSource.USER_SUPPLIED
        )
        if (
            not published_mark_ii
            and electrode_lengths_tuple == nominal_lengths
            and separations_tuple == nominal_gaps
        ):
            dimension_source = DimensionSource.NOMINAL
        st.caption(f"Active dimension provenance: {dimension_source.label}.")

try:
    definition = TrapDefinition(
        kind=TrapKind(kind_value),
        total_electrodes=total_electrodes,
        door_electrodes=door_electrodes,
        electrode_length_mm=electrode_length,
        separation_mm=separation,
        inner_radius_mm=inner_radius,
        downstream_edge_mm=downstream_edge,
        applied_voltage_v=well_voltage,
    )
    configuration = TrapConfiguration(
        definition,
        central_electrodes=central,
        door_start_electrode=door_start,
        electrode_lengths_mm=electrode_lengths_tuple,
        separations_mm=separations_tuple,
        dimension_source=dimension_source,
    )
    well = well_geometry(configuration)
    geometry_error = None
except Exception as exc:  # dashboard must explain invalid input rather than crash
    geometry_error = str(exc)
    definition = MARK_II
    configuration = TrapConfiguration(MARK_II, central_electrodes=3)
    well = well_geometry(configuration)


# -----------------------------------------------------------------------------
# Scientific data/source controls
# -----------------------------------------------------------------------------
private_available = (
    PRIVATE_BEAM.exists() and PRIVATE_BFIELD.exists() and any(PRIVATE_BFIELD.glob("BL2Bfield*.txt"))
)

with st.sidebar.expander("2 · Potential model", expanded=False):
    st.info(
        "Method: the complete zero-to-infinity Bertram solution, evaluated with its "
        "convergent Bessel-zero residue representation. No transform-grid kernel is used."
    )
    potential_radius_step = float(
        st.number_input(
            "Output/interpolation radial step Δr (mm)",
            min_value=0.05,
            max_value=2.0,
            step=0.05,
            key="potential_radius_step",
            help=(
                "Spacing of the saved φ(r,z) table used by plots and transport. It does not "
                "change Bertram's equation; a smaller value makes interpolation finer and calculation slower."
            ),
        )
    )
    potential_z_step = float(
        st.number_input(
            "Output/interpolation axial step Δz (mm)",
            min_value=0.05,
            max_value=2.0,
            step=0.05,
            key="potential_z_step",
            help=(
                "Axial spacing of the evaluated potential table. The Bertram integral is "
                "evaluated directly at every table point."
            ),
        )
    )
    sim_z_min = float(st.number_input("Simulation z minimum (mm)", step=1.0, key="sim_z_min"))
    sim_z_max = float(st.number_input("Simulation z maximum (mm)", step=1.0, key="sim_z_max"))
    maximum_allowed_radius = max(0.1, inner_radius - 0.01)
    _ss()["potential_max_radius"] = float(
        np.clip(_ss()["potential_max_radius"], 0.1, maximum_allowed_radius)
    )
    potential_max_radius = float(
        st.number_input(
            "Potential interpolation radius limit (mm)",
            min_value=0.1,
            max_value=maximum_allowed_radius,
            step=0.1,
            key="potential_max_radius",
        )
    )
    show_advanced_potential = st.checkbox(
        "Show advanced numerical controls", key="show_advanced_potential"
    )
    manual_sensitivity_kmax = float(_ss()["kmax_sensitivity_input"])
    if show_advanced_potential:
        st.caption(
            "Automatic convergence remains the production default. For each geometry the application evaluates "
            "the literal I₀(kr)/I₀(kR) Bertram integral at representative probes, increasing "
            "k maximum through 1.485, 2, 4, 8, 16, 24 and 32 mm⁻¹ until successive results "
            "agree within 10⁻¹⁰ of the applied voltage. The full grid then uses a 4,096-mode "
            "mathematically equivalent acceleration and is rejected if it disagrees with the "
            "literal integral. The selected k maximum, sample count, tolerance and discrepancy "
            "are saved with every run. A user-selected finite cutoff can be evaluated separately "
            "on the Potential page; it never silently replaces the verified production grid."
        )
        st.success(
            "Validated automatic Bertram convergence active · 8,192 intervals per mm⁻¹ · "
            "no clipping or zero forcing"
        )
        manual_sensitivity_kmax = float(
            st.number_input(
                "User k maximum for cutoff sensitivity (mm⁻¹)",
                min_value=0.001,
                max_value=64.0,
                step=0.05,
                format="%.6f",
                key="kmax_sensitivity_input",
                help=(
                    "Evaluated only when requested on the Electrostatic potential page. "
                    "At least 1,024 intervals and 8,192 intervals per mm⁻¹ are used so the cutoff, not a coarse grid, controls the comparison."
                ),
            )
        )
        bertram_series_modes = VALIDATED_BERTRAM_MODES
        bertram_chunk_size = VALIDATED_BERTRAM_CHUNK
    else:
        bertram_series_modes = VALIDATED_BERTRAM_MODES
        bertram_chunk_size = VALIDATED_BERTRAM_CHUNK

with st.sidebar.expander("3 · Magnetic field", expanded=False):
    field_sources = [
        "Synthetic demonstration field (bundled)",
        "Upload calculated field text files",
    ]
    if private_available:
        field_sources.insert(0, "Restricted calculated field")
    if _ss().get("calculated_field_source") not in field_sources:
        _ss()["calculated_field_source"] = "Synthetic demonstration field (bundled)"
    calculated_field_source = st.selectbox(
        "Calculated-field dataset", field_sources, key="calculated_field_source"
    )
    previous_field_source = _ss().get("last_calculated_field_source")
    if previous_field_source != calculated_field_source:
        _ss()["simulation_field_choice"] = (
            CALCULATED_FIELD_OPTION
            if calculated_field_source.startswith("Upload")
            else SCENARIO_FIELD_OPTION
        )
        _ss()["last_calculated_field_source"] = calculated_field_source
    if calculated_field_source.startswith("Synthetic"):
        st.caption(
            "Synthetic solenoid field. All nine y planes are loaded, with 17 x positions and "
            "400 z positions per plane. The map covers ±8 mm transversely and 0 to 400 mm along z."
        )
    uploaded_field_files = None
    if calculated_field_source.startswith("Upload"):
        uploaded_field_files = st.file_uploader(
            "Select one or more 7-column B-field files",
            type=["txt", "dat", "csv"],
            accept_multiple_files=True,
        )
        if uploaded_field_files:
            uploaded_names = "<br>".join(
                html.escape(str(uploaded.name)) for uploaded in uploaded_field_files
            )
            st.markdown(
                f'<div class="selection-note"><strong>Selected field files:</strong><br>{uploaded_names}</div>',
                unsafe_allow_html=True,
            )
            try:
                uploaded_preview = _load_field_from_uploads(
                    tuple(
                        (str(uploaded.name), uploaded.getvalue())
                        for uploaded in uploaded_field_files
                    )
                )
                st.success(
                    "Uploaded grid validated: "
                    f"{uploaded_preview.x_m.size} × {uploaded_preview.y_m.size} × "
                    f"{uploaded_preview.z_m.size} regular nodes."
                )
            except Exception as exc:
                st.error(f"Uploaded field cannot be used: {exc}")
    simulation_field_choice = st.radio(
        "Magnetic field used by simulation",
        [SCENARIO_FIELD_OPTION, CALCULATED_FIELD_OPTION, UNIFORM_FIELD_OPTION],
        key="simulation_field_choice",
        help=(
            "Choose explicitly whether the named scenario supplies its field mode, the selected "
            "calculated grid is bound to transport, or the editable uniform field is used."
        ),
    )
    if simulation_field_choice == CALCULATED_FIELD_OPTION:
        st.info(f"Active simulation field: {calculated_field_source}")
    elif simulation_field_choice == UNIFORM_FIELD_OPTION:
        st.info("Active simulation field: editable uniform axial field")
    uniform_field_strength = float(
        st.number_input(
            "Uniform B strength (T)",
            min_value=0.001,
            step=0.01,
            format="%.6f",
            key="uniform_field_strength",
        )
    )

with st.sidebar.expander("4 · Neutron beam", expanded=False):
    beam_sources = ["Synthetic demonstration beam (bundled)", "Upload TIFF / NPY"]
    if PRIVATE_BEAM.exists():
        beam_sources.insert(0, "Restricted beam profile")
    if _ss().get("beam_source_label") not in beam_sources:
        _ss()["beam_source_label"] = "Synthetic demonstration beam (bundled)"
    beam_source_label = st.selectbox("Beam-image dataset", beam_sources, key="beam_source_label")
    if beam_source_label.startswith("Synthetic"):
        st.caption(
            "Deterministic circular signal with a removable planar background. It tests "
            "the image-to-radial-PDF workflow and is not experimental beam evidence."
        )
    uploaded_beam = None
    # Inactive TIFF fields in older downloaded configurations may be null.
    # Treat that as the first image instead of passing None to int().
    beam_tiff_frame_index = int(_ss().get("beam_tiff_frame_index") or 0)
    detected_beam_regions: list[Any] = []
    if beam_source_label.startswith("Upload"):
        uploaded_beam = st.file_uploader(
            "Beam image", type=["tif", "tiff", "npy"], key="uploaded_beam_file"
        )
        if uploaded_beam is not None:
            suffix = Path(uploaded_beam.name).suffix.lower()
            if suffix in {".tif", ".tiff"}:
                try:
                    tiff_frames, tiff_metadata = _cached_tiff_frames(uploaded_beam.getvalue())
                    beam_tiff_frame_index = min(beam_tiff_frame_index, len(tiff_frames) - 1)
                    _ss()["beam_tiff_frame_index"] = beam_tiff_frame_index
                    beam_tiff_frame_index = int(
                        st.selectbox(
                            "TIFF image page",
                            list(range(len(tiff_frames))),
                            format_func=lambda index: (
                                f"Image {index + 1} of {len(tiff_frames)} — "
                                f"{tiff_frames[index].shape[1]} × {tiff_frames[index].shape[0]} px "
                                f"(TIFF page {int(tiff_metadata[index]['page_index']) + 1})"
                            ),
                            key="beam_tiff_frame_index",
                            help="The selected page is displayed in Beam laboratory and saved with the run.",
                        )
                    )
                    st.markdown(
                        f'<div class="selection-note"><strong>Selected beam file:</strong> '
                        f"{html.escape(uploaded_beam.name)}<br><strong>Selected image:</strong> "
                        f"{beam_tiff_frame_index + 1} of {len(tiff_frames)}</div>",
                        unsafe_allow_html=True,
                    )
                    detected_beam_regions = detect_beam_regions(tiff_frames[beam_tiff_frame_index])
                    montage_identity = (
                        f"{uploaded_beam.name}:{hashlib.sha256(uploaded_beam.getvalue()).hexdigest()}:"
                        f"{beam_tiff_frame_index}"
                    )
                    if _ss().get("beam_montage_identity") != montage_identity:
                        _ss()["beam_montage_identity"] = montage_identity
                        _ss()["beam_detected_region_index"] = 0
                        if detected_beam_regions:
                            _ss()["beam_crop_mode"] = "Use selected detected exposure"
                    if len(tiff_frames) == 1 and len(detected_beam_regions) > 1:
                        st.info(
                            f"This TIFF has one page containing {len(detected_beam_regions)} "
                            "separate beam exposures. Choose the exposure below; the TIFF-page "
                            "selector alone cannot separate a montage."
                        )
                    if detected_beam_regions:
                        region_options = list(range(len(detected_beam_regions)))
                        selected_region = min(
                            int(_ss().get("beam_detected_region_index") or 0),
                            len(region_options) - 1,
                        )
                        _ss()["beam_detected_region_index"] = selected_region
                        st.selectbox(
                            "Detected beam exposure",
                            region_options,
                            key="beam_detected_region_index",
                            format_func=lambda index: (
                                f"Exposure {index + 1} of {len(detected_beam_regions)} · "
                                f"center ({detected_beam_regions[index].centroid_x_px:.1f}, "
                                f"{detected_beam_regions[index].centroid_y_px:.1f}) px · "
                                f"peak {detected_beam_regions[index].peak_intensity:.6g}"
                            ),
                            help=(
                                "Connected bright regions are offered only as crop choices. "
                                "The selected pixel data remain unchanged."
                            ),
                        )
                    try:
                        detected_pixel_size_mm = infer_pixel_size_mm(
                            tiff_metadata[beam_tiff_frame_index]
                        )
                    except (TypeError, ValueError, ZeroDivisionError):
                        detected_pixel_size_mm = None
                    use_tiff_pixel_calibration = st.checkbox(
                        "Use pixel calibration stored in this TIFF",
                        key="use_tiff_pixel_calibration",
                        disabled=detected_pixel_size_mm is None,
                        help=(
                            "Uses XResolution and ResolutionUnit from the selected TIFF page. "
                            "Disable only when an independent calibration supersedes the file metadata."
                        ),
                    )
                    if detected_pixel_size_mm is not None:
                        calibration_identity = (
                            f"{uploaded_beam.name}:{beam_tiff_frame_index}:"
                            f"{detected_pixel_size_mm:.12g}"
                        )
                        if (
                            use_tiff_pixel_calibration
                            and _ss().get("beam_pixel_calibration_identity") != calibration_identity
                        ):
                            _ss()["pixel_size_mm"] = detected_pixel_size_mm
                            _ss()["beam_pixel_calibration_identity"] = calibration_identity
                        st.caption(
                            f"TIFF resolution metadata: {detected_pixel_size_mm:.6f} mm/pixel."
                        )
                    else:
                        st.warning(
                            "This TIFF page has no usable physical resolution tag; enter the "
                            "independently known pixel size below."
                        )
                except Exception as exc:
                    st.error(f"TIFF pages could not be inspected: {exc}")
            else:
                st.markdown(
                    f'<div class="selection-note"><strong>Selected beam file:</strong> '
                    f"{html.escape(uploaded_beam.name)}</div>",
                    unsafe_allow_html=True,
                )
    pixel_size_mm = float(
        st.number_input(
            "Image pixel size (mm)", min_value=0.001, step=0.01, format="%.6f", key="pixel_size_mm"
        )
    )
    crop_options = ["Use full loaded array"]
    if detected_beam_regions:
        crop_options.append("Use selected detected exposure")
    crop_options.extend(
        [
            "Draw rectangle in Beam laboratory",
            "Brightest-pixel ±N crop",
            "Manual pixel rectangle",
        ]
    )
    if _ss().get("beam_crop_mode") not in crop_options:
        _ss()["beam_crop_mode"] = (
            "Use selected detected exposure" if detected_beam_regions else "Use full loaded array"
        )
    beam_crop_mode = st.selectbox(
        "Crop before analysis",
        crop_options,
        help=(
            "Draw a crop on the displayed selected image, center a square on the brightest "
            "pixel, or enter exact pixel bounds."
        ),
        key="beam_crop_mode",
    )
    beam_crop_half_width = int(_ss()["beam_crop_half_width"])
    beam_manual_crop = str(_ss()["beam_manual_crop"])
    if beam_crop_mode.startswith("Brightest"):
        beam_crop_half_width = int(
            st.number_input(
                "Half-width N (pixels)",
                min_value=1,
                max_value=4096,
                step=1,
                key="beam_crop_half_width",
            )
        )
    elif beam_crop_mode.startswith("Manual"):
        beam_manual_crop = st.text_input("Manual crop x0,x1,y0,y1 (pixels)", key="beam_manual_crop")
    if beam_source_label.startswith("Upload"):
        intensity_transform = st.selectbox(
            "Stored-value interpretation",
            ["raw", "square"],
            format_func=lambda value: (
                "Already intensity / PSL — do not transform"
                if value == "raw"
                else "Raw scanner code — convert with RawColor²"
            ),
            help=(
                "Choose from input provenance, not appearance. Recovered image-conversion "
                "procedures use RawColor² for raw scanner codes; an already-linear PSL image "
                "must not be squared again. The selection is saved with the run."
            ),
            key="intensity_transform",
        )
        st.caption(
            "Input calibration is explicit: use RawColor² only for original scanner codes; "
            "use no transform for exported intensity/PSL pixels."
        )
    else:
        _ss()["intensity_transform"] = "raw"
        intensity_transform = "raw"
        st.caption(
            "This bundled array is already an intensity image; no additional transform is applied."
        )
    centroid_method = "gaussian"
    probability_convention = st.selectbox(
        "Radius sampling",
        ["legacy_intensity", "area_weighted"],
        format_func=lambda k: (
            "Circular mean (historical)" if k == "legacy_intensity" else "Weight by annular area"
        ),
        key="probability_convention",
        help="Select area weighting for a density per unit area. This changes the sampled beam.",
    )
    radius_limit = float(
        st.number_input(
            "Upstream radius limit (mm)",
            min_value=0.0,
            step=0.1,
            key="beam_radius_limit",
            help="Zero keeps the full profile. A positive limit defines a different beam and renormalizes its probability.",
        )
    )
    source_radial_axis = False
    source_domain_mode = SourceDomainMode(
        st.selectbox(
            "Finite-field source coverage",
            [SourceDomainMode.STRICT.value, SourceDomainMode.CONDITIONAL.value],
            format_func=lambda value: (
                "Strict: stop if any sampled source vertex is unsupported"
                if value == SourceDomainMode.STRICT.value
                else "Conditional domain: replace each unsupported proposal"
            ),
            key="source_domain_mode",
            help=(
                "Strict mode preserves the declared beam distribution and is required for a "
                "scientific comparison. Conditional mode is an explicitly labeled sensitivity "
                "study for finite maps. It replaces only each unsupported proposal—not the "
                "whole run—and exports the rejected-proposal count."
            ),
        )
    )
    background_mode = st.selectbox(
        "Background removal",
        ["ROI planar fit", "ROI mean", "ROI median", "Border median", "Manual constant", "None"],
        key="background_mode",
    )
    manual_background = float(_ss()["manual_background"])
    if background_mode == "Manual constant":
        manual_background = float(
            st.number_input("Background level", format="%.6g", key="manual_background")
        )

with st.sidebar.expander("5 · Monte Carlo", expanded=False):
    recipe_mode = st.selectbox(
        "Simulation scenario", [PRESET_SCENARIO, CUSTOM_SCENARIO], key="recipe_mode"
    )
    cases = MARK_II_CASES if definition.kind is TrapKind.MARK_II else MARK_III_CASES
    case_id = int(
        st.selectbox(
            "Case",
            sorted(cases),
            disabled=recipe_mode == CUSTOM_SCENARIO,
            format_func=lambda x: f"Case {x} — {cases[x].description}",
            key="case_id",
            help="The complete selected case name is repeated immediately below and appears on hover.",
        )
    )
    selected_case_name = f"Case {case_id} — {cases[case_id].description}"
    escaped_case_name = html.escape(selected_case_name, quote=True)
    st.markdown(
        f'<div class="selection-note" title="{escaped_case_name}"><strong>Selected:</strong> {escaped_case_name}</div>',
        unsafe_allow_html=True,
    )
    if recipe_mode == CUSTOM_SCENARIO:
        manual_field_mode = FieldMode(
            st.selectbox(
                "Field mode",
                [FieldMode.CALCULATED.value, FieldMode.UNIFORM.value],
                key="manual_field_mode",
            )
        )
        manual_beam_mode = BeamMode(
            st.selectbox(
                "Beam mode",
                [BeamMode.PROFILE.value, BeamMode.LINE.value],
                key="manual_beam_mode",
            )
        )
        manual_divergent = st.checkbox(
            "Apply beam divergence",
            disabled=manual_beam_mode is BeamMode.LINE,
            key="manual_divergent",
        )
        manual_length_mode = LengthMode(
            st.selectbox(
                "Length mode",
                [LengthMode.UNIFORM.value, LengthMode.MEASURED.value],
                key="manual_length_mode",
            )
        )
    else:
        case_recipe = get_case(definition.kind, case_id)
        manual_field_mode = case_recipe.field_mode
        manual_beam_mode = case_recipe.beam_mode
        manual_divergent = case_recipe.divergent_beam
        manual_length_mode = case_recipe.length_mode
        st.caption(f"Recipe {case_id} uses {case_recipe.length_mode.value} lengths.")

    event_sampling_mode = EventSamplingMode.THESIS_VALIDATED
    trajectory_mode = TrajectoryMode.CHAPTER5_RK4
    init_mode = InitializationMode.THESIS_LEGACY
    st.info(
        "Core method: Nachtmann recoil energy sampled by von Neumann rejection, isotropic "
        "classical velocity, quadrant-safe axial-field guiding-center initialization, and "
        "equal-time guiding-center RK4 transport."
    )
    divergence_upstream_radius = float(
        st.number_input(
            "Upstream beam radius r₁ (mm)",
            min_value=0.001,
            step=0.01,
            key="divergence_upstream_radius",
        )
    )
    divergence_downstream_radius = float(
        st.number_input(
            "Downstream beam radius r₂ (mm)",
            min_value=0.001,
            step=0.01,
            key="divergence_downstream_radius",
        )
    )
    divergence_baseline = float(
        st.number_input(
            "Image separation L (mm)", min_value=0.001, step=1.0, key="divergence_baseline"
        )
    )
    geometric_angle = divergence_angle(
        divergence_upstream_radius, divergence_downstream_radius, divergence_baseline
    )
    beam_plane = float(
        st.number_input(
            "Upstream reference z (mm)",
            step=1.0,
            key="beam_plane",
            help="Keep at 400 mm for the standard geometry, even when simulating a shorter z interval.",
        )
    )
    use_manual_divergence = st.checkbox(
        "Enter divergence angle directly", key="use_manual_divergence"
    )
    use_small_angle = st.checkbox(
        "Use the small-angle formula (Eq. 5.15)",
        key="use_small_angle",
        disabled=use_manual_divergence,
    )
    approximate_angle = divergence_angle(
        divergence_upstream_radius,
        divergence_downstream_radius,
        divergence_baseline,
        small_angle=True,
    )
    calculated_divergence = approximate_angle if use_small_angle else geometric_angle
    typed_angle = float(
        st.number_input(
            "Divergence angle (rad)",
            min_value=0.0,
            max_value=1.570796326,
            step=0.00001,
            format="%.9f",
            disabled=not use_manual_divergence,
            key="manual_divergence_value",
        )
    )
    divergence_value = typed_angle if use_manual_divergence else float(calculated_divergence)
    if not 0 <= divergence_value < np.pi / 2:
        st.error(
            "For a diverging beam, choose radii with r₂ ≥ r₁ and an angle below π/2, or enter an angle directly."
        )
        st.stop()
    st.caption(
        f"Selected angle {1000 * divergence_value:.6f} mrad. From radii {1000 * calculated_divergence:.6f} mrad. Only divergent profiles use this angle."
    )
    rk_multiplier = float(
        st.number_input(
            "RK time step (× birth cyclotron period)", min_value=0.05, step=0.5, key="rk_multiplier"
        )
    )
    field_line_step = float(_ss()["field_line_step"])
    max_field_steps = int(
        st.number_input(
            "Maximum trajectory steps",
            min_value=100,
            step=500,
            key="max_field_steps",
            help=(
                "Safety ceiling on equal-time RK4 updates for one proton. Reaching it before "
                "a verified exit or reflections from both ends is a numerical-quality "
                "failure. Increase it only after checking the field/potential domains and "
                "time-step convergence."
            ),
        )
    )
    allow_spatial_completion = False
    _ss()["allow_spatial_completion"] = False
    st.caption(
        "Transport uses equal-time guiding-center RK4 only. No spatial-completion "
        "fallback is enabled; reaching the step ceiling remains a numerical-quality failure."
    )
    n_vertices = int(
        st.number_input(
            "Interactive vertices / plotting sample size",
            min_value=1,
            step=100,
            key="n_vertices",
            help=(
                "In fixed-vertex mode this is the total number of decay vertices simulated. "
                "In fixed-trapped production mode the run stops at the trapped-proton target; "
                "this value controls only the in-memory plotting sample. The complete event table "
                "is streamed separately when complete export is enabled."
            ),
        )
    )
    write_complete_event_archive = st.checkbox(
        "Save every production event to compressed CSV",
        key="write_complete_event_archive",
        help=(
            "Writes each vector batch incrementally, so every produced decay vertex is exported "
            "without retaining the full table in RAM. Disable only for intentionally summary-only "
            "very-large runs when disk usage and export time are unacceptable."
        ),
    )
    st.caption(
        "Fixed-target production determines the decay-vertex count automatically. "
        f"Plots use up to {n_vertices:,} real events; "
        + (
            "the downloadable event archive contains every event."
            if write_complete_event_archive
            else "complete event export is explicitly disabled for this run."
        )
    )
    draw_seed = st.checkbox("Draw a new seed for each run or scan", key="random_seed_mode")
    seed = int(st.number_input("Seed", min_value=0, step=1, key="seed", disabled=draw_seed))
    st.caption(
        "For a replay, switch off the draw and enter the saved seed. A scan draws once, then follows the seed policy below."
    )
    same_seed_scan = st.checkbox(
        "Use common random-number seeds for sensitivity scans",
        key="same_seed_scan",
        help=(
            "Off is the default for correction factors because independent-run uncertainty "
            "then applies directly. Turn this on only for paired sensitivity comparisons; "
            "the dashboard will not label an independent-run error bar as covariance-aware."
        ),
    )
    production_batch_size = int(
        st.number_input(
            "Production vector batch size",
            min_value=1000,
            max_value=250000,
            step=1000,
            key="production_batch_size",
            help=(
                "Execution-only memory/speed control. It does not alter the RK4 equations or "
                "time step, but it is recorded because vector partitioning affects the seeded "
                "random stream. 50,000 is suitable for most laptops."
            ),
        )
    )

st.sidebar.markdown("---")
# Runtime status is always visible and gives a direct recovery instruction.
executable = str(Path(sys.executable).resolve())
project_venv = (ROOT / ".venv").resolve()
running_project_venv = Path(sys.prefix).resolve() == project_venv
global_conda = (
    "anaconda" in executable.lower() or "conda" in executable.lower()
) and not running_project_venv
if geometry_error:
    st.sidebar.error(f"Geometry input is invalid: {geometry_error}")


# -----------------------------------------------------------------------------
# Runtime builders — all fail with useful messages, never silent substitutions.
# -----------------------------------------------------------------------------
@lru_cache(maxsize=256)
def _sha256_file_version(path_text: str, mtime_ns: int, size: int) -> str:
    del mtime_ns, size
    digest = hashlib.sha256()
    with Path(path_text).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _sha256_file(path: Path) -> str:
    stat = path.stat()
    return _sha256_file_version(str(path.resolve()), stat.st_mtime_ns, stat.st_size)


def mapped_field_names() -> list[str]:
    if calculated_field_source.startswith("Upload"):
        return [item.name for item in uploaded_field_files or []]
    directory = (
        SYNTHETIC_FIELD if calculated_field_source.startswith("Synthetic") else PRIVATE_BFIELD
    )
    return [path.name for path in field_tables(directory)]


def selected_field_sha256() -> str | None:
    """Hash the exact local/uploaded field evidence used by the active setup."""
    digest = hashlib.sha256()
    if calculated_field_source.startswith(("Private", "Synthetic")):
        directory = (
            SYNTHETIC_FIELD if calculated_field_source.startswith("Synthetic") else PRIVATE_BFIELD
        )
        for path in field_tables(directory):
            digest.update(path.name.encode("utf-8"))
            digest.update(bytes.fromhex(_sha256_file(path)))
        return digest.hexdigest()
    if uploaded_field_files:
        for uploaded in uploaded_field_files:
            digest.update(str(uploaded.name).encode("utf-8"))
            digest.update(uploaded.getvalue())
        return digest.hexdigest()
    return None


def selected_beam_sha256() -> str | None:
    """Hash the exact local/uploaded beam image used by the active setup."""
    if beam_source_label.startswith("Private"):
        return _sha256_file(PRIVATE_BEAM) if PRIVATE_BEAM.exists() else None
    if beam_source_label.startswith("Synthetic"):
        return _sha256_file(SYNTHETIC_BEAM) if SYNTHETIC_BEAM.exists() else None
    if uploaded_beam is not None:
        return hashlib.sha256(uploaded_beam.getvalue()).hexdigest()
    return None


def current_case() -> MonteCarloCase:
    if recipe_mode == PRESET_SCENARIO:
        case = get_case(definition.kind, case_id)
    else:
        case = MonteCarloCase(
            case_id=99,
            field_mode=manual_field_mode,
            beam_mode=manual_beam_mode,
            divergent_beam=bool(manual_divergent and manual_beam_mode == BeamMode.PROFILE),
            length_mode=manual_length_mode,
            description="Custom user-defined field/beam/divergence/length recipe",
        )
    if simulation_field_choice == CALCULATED_FIELD_OPTION:
        return replace(
            case,
            field_mode=FieldMode.CALCULATED,
            description=f"{case.description}; selected calculated-field dataset",
        )
    if simulation_field_choice == UNIFORM_FIELD_OPTION:
        return replace(
            case,
            field_mode=FieldMode.UNIFORM,
            description=f"{case.description}; selected uniform axial field",
        )
    return case


def load_calculated_field() -> MagneticField:
    if calculated_field_source.startswith("Private"):
        if not private_available:
            raise FileNotFoundError("restricted field files are not included in this installation")
        return _load_field_from_directory(str(PRIVATE_BFIELD), selected_field_sha256() or "")
    if calculated_field_source.startswith("Synthetic"):
        if not SYNTHETIC_FIELD.exists():
            raise FileNotFoundError("bundled synthetic B-field file is missing")
        return _load_field_from_directory(str(SYNTHETIC_FIELD), selected_field_sha256() or "")
    if not uploaded_field_files:
        raise ValueError("upload one or more 7-column B-field files")
    payload = tuple((str(uploaded.name), uploaded.getvalue()) for uploaded in uploaded_field_files)
    return _load_field_from_uploads(payload)


def calculated_field_rows_for_display() -> np.ndarray:
    """Return the currently selected calculated-field rows for table/export views.

    Rows are exposed for audit, visualization, and export.
    Rows are returned as x,y,z,Bx,By,Bz,B with SI units (m,T).  A sixth-column
    upload is accepted and |B| is calculated explicitly rather than silently
    assuming it was present.
    """
    if calculated_field_source.startswith("Private"):
        if not private_available:
            raise FileNotFoundError("restricted field files are not included in this installation")
        rows, _ = load_bfield_rows(PRIVATE_BFIELD)
        return rows
    if calculated_field_source.startswith("Synthetic"):
        rows, _ = load_bfield_rows(SYNTHETIC_FIELD)
        return rows
    if not uploaded_field_files:
        raise ValueError("upload one or more magnetic-field files first")
    rows = load_bfield_upload_rows(
        tuple((str(uploaded.name), uploaded.getvalue()) for uploaded in uploaded_field_files)
    )
    return np.column_stack((rows, np.linalg.norm(rows[:, 3:6], axis=1)))


def active_field(case: MonteCarloCase):
    if case.field_mode is FieldMode.UNIFORM:
        return UniformMagneticField(uniform_field_strength)
    return load_calculated_field()


def _apply_beam_crop(image: np.ndarray) -> tuple[np.ndarray, dict[str, Any]]:
    """Apply the explicitly selected pre-analysis crop.

    The brightest-pixel mode extracts a square region extending N pixels on either
    side. The implementation checks bounds and records the exact crop in metadata.
    """
    array = np.asarray(image, dtype=float)
    if array.ndim != 2:
        raise ValueError(f"beam image must be 2-D; got shape {array.shape}")
    height, width = array.shape
    if beam_crop_mode == "Use full loaded array":
        return array, {"mode": "full", "x0": 0, "x1": width, "y0": 0, "y1": height}
    if beam_crop_mode.startswith("Use selected detected"):
        regions = detect_beam_regions(array)
        if not regions:
            raise ValueError(
                "No isolated beam exposure was detected on this image. Draw or enter a crop instead."
            )
        index = int(_ss().get("beam_detected_region_index", 0))
        if index < 0 or index >= len(regions):
            raise ValueError(f"Detected beam exposure {index + 1} is unavailable")
        region = regions[index]
        x0, x1, y0, y1 = region.bounds
        return array[y0:y1, x0:x1], {
            "mode": "detected_exposure",
            "detected_exposure_number": index + 1,
            "detected_exposure_count": len(regions),
            **region.as_dict(),
            "x0": x0,
            "x1": x1,
            "y0": y0,
            "y1": y1,
        }
    if beam_crop_mode.startswith("Draw rectangle"):
        selected = _ss().get("beam_interactive_crop")
        if not isinstance(selected, (list, tuple)) or len(selected) != 4:
            raise ValueError(
                "No interactive crop has been applied. Open Beam laboratory, draw a box on "
                "the selected image, and click 'Use selected box as crop'."
            )
        x0, x1, y0, y1 = (int(value) for value in selected)
        if not (0 <= x0 < x1 <= width and 0 <= y0 < y1 <= height):
            raise ValueError(
                f"Saved interactive crop {(x0, x1, y0, y1)} is outside the {width}×{height} image"
            )
        return array[y0:y1, x0:x1], {
            "mode": "interactive_box",
            "x0": x0,
            "x1": x1,
            "y0": y0,
            "y1": y1,
        }
    if beam_crop_mode.startswith("Brightest"):
        row, col = np.unravel_index(int(np.nanargmax(array)), array.shape)
        n = int(beam_crop_half_width)
        x0, x1 = col - n, col + n + 1
        y0, y1 = row - n, row + n + 1
        if x0 < 0 or y0 < 0 or x1 > width or y1 > height:
            raise ValueError(
                f"The brightest-pixel ±{n} crop would extend outside the {width}×{height} image. "
                "Use a smaller N or choose the full/manual crop mode."
            )
        return array[y0:y1, x0:x1], {
            "mode": "brightest_pixel",
            "center_col": int(col),
            "center_row": int(row),
            "half_width": n,
            "x0": x0,
            "x1": x1,
            "y0": y0,
            "y1": y1,
        }
    try:
        parts = [int(item.strip()) for item in beam_manual_crop.split(",")]
    except ValueError as exc:
        raise ValueError("Manual crop must contain four integers: x0,x1,y0,y1") from exc
    if len(parts) != 4:
        raise ValueError("Manual crop must contain four integers: x0,x1,y0,y1")
    x0, x1, y0, y1 = parts
    if not (0 <= x0 < x1 <= width and 0 <= y0 < y1 <= height):
        raise ValueError(f"Manual crop {(x0, x1, y0, y1)} is outside the {width}×{height} image")
    return array[y0:y1, x0:x1], {"mode": "manual", "x0": x0, "x1": x1, "y0": y0, "y1": y1}


def _register_beam_workflow_source(identity: str) -> None:
    state = _ss()
    previous = state.get("beam_workflow_source_identity")
    if previous is not None and previous != identity:
        for key in (
            "beam_interactive_crop",
            "beam_selected_crop_box",
            "beam_selected_background_box",
            "beam_selected_background_boxes",
            "beam_roi_rectangles",
            "beam_roi_shape",
            "beam_roi_editor_revision",
            "beam_selection_revision",
        ):
            state.pop(key, None)
    state["beam_workflow_source_identity"] = identity


def load_beam_source_array() -> tuple[np.ndarray, str, dict[str, Any]]:
    """Return the selected full beam image before cropping."""
    if beam_source_label.startswith("Private"):
        if not PRIVATE_BEAM.exists():
            raise FileNotFoundError("restricted beam array is missing")
        raw = np.asarray(np.load(PRIVATE_BEAM), dtype=float)
        _register_beam_workflow_source(f"private:{_sha256_file(PRIVATE_BEAM)}")
        return raw, "beam.npy", {"container": "npy", "frame_index": 0}
    if beam_source_label.startswith("Synthetic"):
        if not SYNTHETIC_BEAM.exists():
            raise FileNotFoundError("bundled synthetic beam array is missing")
        raw = np.asarray(np.load(SYNTHETIC_BEAM), dtype=float)
        _register_beam_workflow_source(f"synthetic:{_sha256_file(SYNTHETIC_BEAM)}")
        return raw, "synthetic_beam.npy", {"container": "npy", "frame_index": 0}
    if uploaded_beam is None:
        raise ValueError("upload a TIFF or NPY beam image")
    suffix = Path(uploaded_beam.name).suffix.lower()
    if suffix == ".npy":
        raw = np.asarray(np.load(io.BytesIO(uploaded_beam.getvalue())), dtype=float)
        if raw.ndim != 2:
            raise ValueError(f"uploaded NPY beam image must be 2-D; got {raw.shape}")
        _register_beam_workflow_source(
            f"upload:{uploaded_beam.name}:{selected_beam_sha256()}:frame:0"
        )
        return raw, uploaded_beam.name, {"container": "npy", "frame_index": 0}
    frames, metadata = _cached_tiff_frames(uploaded_beam.getvalue())
    index = int(beam_tiff_frame_index)
    if index < 0 or index >= len(frames):
        raise ValueError(f"selected TIFF image {index + 1} is unavailable")
    _register_beam_workflow_source(
        f"upload:{uploaded_beam.name}:{selected_beam_sha256()}:frame:{index}"
    )
    return (
        np.asarray(frames[index], dtype=float),
        uploaded_beam.name,
        {
            "container": "tiff",
            "frame_index": index,
            "frame_count": len(frames),
            "page_index": int(metadata[index]["page_index"]),
            "plane_index": int(metadata[index]["plane_index"]),
        },
    )


def load_beam_image() -> tuple[np.ndarray, str, dict[str, Any]]:
    raw, name, source_metadata = load_beam_source_array()
    cropped, crop = _apply_beam_crop(raw)
    crop_identity = json.dumps(
        {"name": name, "source": source_metadata, "crop": crop},
        sort_keys=True,
        default=str,
    )
    if _ss().get("beam_analysis_crop_identity") != crop_identity:
        _ss()["beam_analysis_crop_identity"] = crop_identity
        for key in (
            "beam_selected_background_box",
            "beam_selected_background_boxes",
            "beam_roi_rectangles",
            "beam_roi_shape",
            "beam_roi_editor_revision",
            "beam_selection_revision",
        ):
            _ss().pop(key, None)
    pending = _ss().pop("pending_regions", None)
    if pending and pending[2]:
        if pending[0] == selected_beam_sha256() and tuple(pending[1] or ()) == cropped.shape:
            _ss()["beam_roi_shape"] = cropped.shape
            _ss()["beam_roi_rectangles"] = [tuple(map(int, r)) for r in pending[2]]
        else:
            _ss().pop("beam_roi_rectangles", None)
            st.warning(
                "The saved background regions belong to another image or crop. Check the new regions."
            )
    return cropped, name, {**source_metadata, **crop}


def default_rois(shape: tuple[int, int]) -> list[tuple[int, int, int, int]]:
    h, w = shape
    margin_x = max(2, int(round(0.16 * w)))
    margin_y = max(2, int(round(0.16 * h)))
    # The four strips cover the outside border and count the corners once.
    return [
        (0, margin_x, 0, h),
        (w - margin_x, w, 0, h),
        (margin_x, w - margin_x, 0, margin_y),
        (margin_x, w - margin_x, h - margin_y, h),
    ]


def current_rois(shape: tuple[int, int]) -> list[tuple[int, int, int, int]]:
    state = _ss()
    saved = state.get("beam_roi_rectangles")
    saved_shape = state.get("beam_roi_shape")
    if saved_shape == tuple(shape) and isinstance(saved, list) and saved:
        return [tuple(int(value) for value in rectangle) for rectangle in saved]
    rectangles = default_rois(shape)
    state["beam_roi_rectangles"] = rectangles
    state["beam_roi_shape"] = tuple(shape)
    return rectangles


def _set_beam_rois(rectangles: list[tuple[int, int, int, int]], shape: tuple[int, int]) -> None:
    """Atomically replace beam ROIs and invalidate stale widget selections."""
    if not rectangles:
        raise ValueError("at least one background region is required")
    state = _ss()
    state["beam_roi_rectangles"] = [tuple(int(value) for value in item) for item in rectangles]
    state["beam_roi_shape"] = tuple(shape)
    state["beam_selected_background_box"] = None
    state["beam_selected_background_boxes"] = []
    state["beam_roi_editor_revision"] = int(state.get("beam_roi_editor_revision", 0) or 0) + 1
    state["beam_selection_revision"] = int(state.get("beam_selection_revision", 0) or 0) + 1


def active_beam_profile(case: MonteCarloCase, *, full: bool = False):
    if case.beam_mode is BeamMode.LINE:
        return None, None, None, None, None
    raw, name, crop = load_beam_image()
    transformed = transform_intensity(raw, intensity_transform)
    rois = current_rois(transformed.shape)
    fitted_background = None
    coefficients = None
    if background_mode.startswith("ROI planar"):
        corrected, fitted_background, coefficients = remove_planar_background(
            transformed, rois, clip_negative=False
        )
        background_scalar = float(np.mean(fitted_background))
    elif background_mode in ("ROI mean", "ROI median"):
        background_scalar = roi_background(transformed, rois, statistic=background_mode.split()[1])
        corrected = transformed - background_scalar
    elif background_mode == "Border median":
        background_scalar = estimate_background(transformed)
        corrected = transformed - background_scalar
    elif background_mode == "Manual constant":
        background_scalar = manual_background
        corrected = transformed - background_scalar
    else:
        background_scalar = 0.0
        corrected = transformed.copy()

    profile = radial_profile(
        corrected,
        pixel_size_mm=pixel_size_mm,
        background=0.0,
        centroid_method="gaussian",
        probability_convention=probability_convention,
        source=name,
        clip_negative=False,
    )
    profile = restrict_profile(profile, 0 if full else radius_limit)
    return (
        profile,
        raw,
        corrected,
        rois,
        {
            "background": background_scalar,
            "fitted": fitted_background,
            "coefficients": coefficients,
            "background_rois_px": rois if background_mode.startswith("ROI") else [],
            "name": name,
            "crop": crop,
        },
    )


def active_potential(
    target_configuration: TrapConfiguration | None = None,
) -> ElectrostaticPotential:
    if geometry_error:
        raise ValueError(geometry_error)
    if sim_z_max <= sim_z_min:
        raise ValueError("simulation z maximum must exceed z minimum")
    target = target_configuration or configuration
    target_definition = target.definition
    max_r = min(potential_max_radius, target_definition.inner_radius_mm - 0.01)
    return _build_potential_cached(
        POTENTIAL_MODEL_REVISION,
        target_definition.kind.value,
        target_definition.total_electrodes,
        target_definition.door_electrodes,
        target_definition.electrode_length_mm,
        target_definition.separation_mm,
        target_definition.inner_radius_mm,
        target_definition.downstream_edge_mm,
        target_definition.applied_voltage_v,
        target.central_electrodes,
        target.door_start_electrode,
        target.electrode_lengths_mm,
        target.separations_mm,
        potential_radius_step,
        potential_z_step,
        sim_z_min,
        sim_z_max,
        max_r,
        bertram_series_modes,
        bertram_chunk_size,
    )


def settings_for(vertices: int | None = None, *, run_seed: int | None = None) -> SimulationSettings:
    return SimulationSettings(
        n_vertices=vertices or n_vertices,
        seed=seed if run_seed is None else run_seed,
        trajectory_mode=trajectory_mode,
        event_sampling_mode=event_sampling_mode,
        source_domain_mode=source_domain_mode,
        initialization_mode=InitializationMode.THESIS_LEGACY
        if trajectory_mode is TrajectoryMode.HISTORICAL_SOURCE_RK4
        else init_mode,
        z_min_mm=sim_z_min,
        z_max_mm=sim_z_max,
        divergence_angle_rad=divergence_value,
        upstream_radius_mm=divergence_upstream_radius,
        reference_z_upstream_mm=beam_plane,
        field_line_step_mm=field_line_step,
        max_field_steps=max_field_steps,
        time_step_cyclotron_multiplier=rk_multiplier,
        allow_spatial_completion=allow_spatial_completion,
        strict_source_quirks=False,
    )


def configuration_json() -> str:
    case = current_case()
    payload = {
        "application_version": APP_VERSION,
        "geometry": {
            **asdict(definition),
            "kind": definition.kind.value,
            "central_electrodes": configuration.central_electrodes,
            "door_start_electrode": configuration.door_start_electrode,
            "electrode_lengths_mm": configuration.electrode_lengths_mm,
            "separations_mm": configuration.separations_mm,
            "dimension_source": configuration.dimension_source.value,
        },
        "recipe": {
            "mode": recipe_mode,
            "case_id": case_id,
            "field_mode": case.field_mode.value,
            "field_selection": simulation_field_choice,
            "beam_mode": case.beam_mode.value,
            "divergent_beam": case.divergent_beam,
            "length_mode": case.length_mode.value,
            "description": case.description,
        },
        "simulation": asdict(settings_for()),
        "data_sources": {
            "calculated_field": calculated_field_source,
            "calculated_field_sha256": selected_field_sha256(),
            "uniform_field_strength_T": uniform_field_strength,
            "uploaded_field_files": [uploaded.name for uploaded in uploaded_field_files]
            if uploaded_field_files
            else None,
            "beam": beam_source_label,
            "radius_limit_mm": radius_limit,
            "beam_sha256": selected_beam_sha256(),
            "uploaded_beam_file": uploaded_beam.name if uploaded_beam is not None else None,
            "beam_tiff_frame_index": beam_tiff_frame_index
            if uploaded_beam is not None
            and Path(uploaded_beam.name).suffix.lower() in {".tif", ".tiff"}
            else None,
            "beam_detected_region_index": int(_ss().get("beam_detected_region_index", 0))
            if beam_crop_mode.startswith("Use selected detected")
            else None,
            "pixel_size_mm": pixel_size_mm,
            "pixel_size_source": (
                "TIFF resolution metadata"
                if uploaded_beam is not None
                and Path(uploaded_beam.name).suffix.lower() in {".tif", ".tiff"}
                and bool(_ss().get("use_tiff_pixel_calibration", False))
                else "user supplied"
            ),
            "intensity_transform": intensity_transform,
            "centroid_method": centroid_method,
            "probability_convention": probability_convention,
            "background_mode": background_mode,
            "manual_background": manual_background,
            "historical_radial_axis": source_radial_axis,
            "beam_crop_mode": beam_crop_mode,
            "beam_crop_half_width": beam_crop_half_width
            if beam_crop_mode.startswith("Brightest")
            else None,
            "beam_manual_crop": beam_manual_crop if beam_crop_mode.startswith("Manual") else None,
            "beam_interactive_crop": _ss().get("beam_interactive_crop")
            if beam_crop_mode.startswith("Draw rectangle")
            else None,
            "background_rois_px": _ss().get("beam_roi_rectangles")
            if case.beam_mode is BeamMode.PROFILE
            else None,
            "background_roi_shape": _ss().get("beam_roi_shape")
            if case.beam_mode is BeamMode.PROFILE
            else None,
        },
        "potential_numerics": {
            "method": "literal_bertram_auto_verified_residue_acceleration",
            "radius_step_mm": potential_radius_step,
            "z_step_mm": potential_z_step,
            "max_radius_mm": potential_max_radius,
            "bertram_series_modes": bertram_series_modes,
            "bertram_chunk_size": bertram_chunk_size,
            "direct_quadrature_selection": "automatic_successive_k_max_convergence",
            "direct_quadrature_candidates_per_mm": [1.485, 2.0, 4.0, 8.0, 16.0, 24.0, 32.0],
            "direct_quadrature_samples_per_inverse_mm": 8192,
            "direct_quadrature_relative_voltage_tolerance": 1.0e-10,
            "potential_clipping_or_zero_forcing": False,
        },
        "beam_divergence": {
            "upstream_radius_mm": divergence_upstream_radius,
            "downstream_radius_mm": divergence_downstream_radius,
            "baseline_mm": divergence_baseline,
            "angle_rad": divergence_value,
            "manual_override": use_manual_divergence,
            "small_angle": use_small_angle,
            "typed_angle_rad": typed_angle,
        },
        "scan_settings": {"same_seed_across_configurations": same_seed_scan},
        "execution": {
            "production_batch_size": production_batch_size,
            "plotting_event_limit": n_vertices,
            "complete_event_archive": bool(write_complete_event_archive),
            "production_stopping_rule": bool(_ss().get("production_stopping_rule", True)),
            "target_trapped": int(_ss().get("target_trapped", 5000)),
        },
    }
    payload["simulation"]["trajectory_mode"] = "equal_time_guiding_center_rk4"
    payload["simulation"]["event_sampling_mode"] = "nachtmann_von_neumann"
    payload["simulation"]["initialization_mode"] = "axial_field_guiding_center"
    payload["simulation"]["strict_source_quirks"] = False
    payload["simulation"]["allow_spatial_completion"] = allow_spatial_completion
    return json.dumps(payload, indent=2, default=str)


def scientific_input_fingerprint(*, production: bool = False) -> str:
    """Stable identity for controls and uploaded data bytes.

    In fixed-target production, ``n_vertices`` is only the diagnostic reservoir
    size and cannot change aggregate physics.  It is therefore excluded from the
    production identity so increasing the number of plotted events does not
    invalidate an already completed high-statistics result.
    """
    payload = json.loads(configuration_json())
    if production:
        payload.get("simulation", {}).pop("n_vertices", None)
        payload.get("execution", {}).pop("plotting_event_limit", None)
        payload.get("execution", {}).pop("complete_event_archive", None)
    else:
        payload.pop("execution", None)
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)
    digest = hashlib.sha256(canonical.encode("utf-8"))
    for uploaded in uploaded_field_files or []:
        digest.update(str(uploaded.name).encode("utf-8"))
        digest.update(uploaded.getvalue())
    if uploaded_beam is not None:
        digest.update(str(uploaded_beam.name).encode("utf-8"))
        digest.update(uploaded_beam.getvalue())
    return digest.hexdigest()[:16]


def run_fingerprint(*, production: bool, target_trapped: int) -> str:
    """Stable identity for every scientific input that controls a run."""
    payload = {
        "scientific_inputs": scientific_input_fingerprint(production=production),
    }
    payload["run_mode"] = {
        "archive": bool(write_complete_event_archive) if production else False,
        "display_limit": n_vertices,
        "fixed_trapped_target": bool(production),
        "target_trapped": int(target_trapped) if production else None,
        "production_batch_size": int(production_batch_size) if production else None,
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]


def digital_twin_input_fingerprint() -> str:
    """Identity of only the controls that can alter the physical 3-D scene."""
    payload = json.loads(configuration_json())
    scene_payload = {
        "geometry": payload.get("geometry"),
        "field_mode": payload.get("recipe", {}).get("field_mode"),
        "field_source": {
            key: payload.get("data_sources", {}).get(key)
            for key in (
                "calculated_field",
                "calculated_field_sha256",
                "uploaded_field_files",
                "uniform_field_strength_T",
            )
        },
        "potential_numerics": payload.get("potential_numerics"),
        "z_bounds": {
            key: payload.get("simulation", {}).get(key) for key in ("z_min_mm", "z_max_mm")
        },
    }
    canonical = json.dumps(scene_payload, sort_keys=True, separators=(",", ":"), default=str)
    digest = hashlib.sha256(canonical.encode("utf-8"))
    for uploaded in uploaded_field_files or []:
        digest.update(str(uploaded.name).encode("utf-8"))
        digest.update(uploaded.getvalue())
    return digest.hexdigest()[:16]


def field_line_input_fingerprint() -> str:
    """Identity of field data only, so geometry edits do not retrace B lines."""
    payload = json.loads(configuration_json())
    field_payload = {
        "field_mode": payload.get("recipe", {}).get("field_mode"),
        "field_source": {
            key: payload.get("data_sources", {}).get(key)
            for key in (
                "calculated_field",
                "calculated_field_sha256",
                "uploaded_field_files",
                "uniform_field_strength_T",
            )
        },
        "z_bounds": {
            key: payload.get("simulation", {}).get(key) for key in ("z_min_mm", "z_max_mm")
        },
    }
    canonical = json.dumps(field_payload, sort_keys=True, separators=(",", ":"), default=str)
    digest = hashlib.sha256(canonical.encode("utf-8"))
    for uploaded in uploaded_field_files or []:
        digest.update(str(uploaded.name).encode("utf-8"))
        digest.update(uploaded.getvalue())
    return digest.hexdigest()[:16]


def _history_row(
    detailed: DetailedSimulationResult,
    run_configuration: TrapConfiguration,
) -> dict[str, Any]:
    summary = detailed.summary
    untrapped = summary.escaped_upstream + summary.escaped_downstream
    groups = electrode_groups(run_configuration)
    run_well = well_geometry(run_configuration)
    potential_numerics = summary.metadata.get("potential_numerics", {})
    if not isinstance(potential_numerics, dict):
        potential_numerics = {}

    def diagnostic(name: str, fallback: float | str | None = None) -> Any:
        return potential_numerics.get(f"diagnostic_{name}", fallback)

    beam_crop = summary.metadata.get("beam_crop", {})
    if not isinstance(beam_crop, dict):
        beam_crop = {}
    return {
        "run_time": time.strftime("%Y-%m-%d %H:%M:%S"),
        "run_id": str(summary.metadata.get("run_fingerprint", "")),
        "trap": summary.trap_kind.label,
        "configuration": (
            f"{run_configuration.definition.door_electrodes}-"
            f"{run_configuration.central_electrodes}-"
            f"{run_configuration.definition.door_electrodes}"
        ),
        "door_start_electrode": int(run_configuration.door_start_electrode),
        "door_electrodes": ",".join(str(value) for value in groups.door),
        "central_electrodes": ",".join(str(value) for value in groups.central),
        "mirror_electrodes": ",".join(str(value) for value in groups.mirror),
        "mirror_z_interval_mm": f"{run_well.mirror_low_mm:.9g},{run_well.mirror_high_mm:.9g}",
        "central_z_interval_mm": f"{run_well.central_low_mm:.9g},{run_well.central_high_mm:.9g}",
        "door_z_interval_mm": f"{run_well.door_low_mm:.9g},{run_well.door_high_mm:.9g}",
        "door_width_d1_mm": float(run_well.door_width_mm),
        "central_width_2l_mm": float(2.0 * run_well.half_width_mm),
        "mirror_width_d2_mm": float(run_well.mirror_width_mm),
        "electrode_radius_R_mm": float(run_configuration.definition.inner_radius_mm),
        "dimension_source": run_configuration.dimension_source.label,
        "case": int(summary.case_id),
        "case_name": str(summary.metadata.get("case_description", "")),
        "stopping_rule": str(summary.metadata.get("stopping_rule", "fixed_vertices")),
        "target_trapped": summary.metadata.get("target_trapped"),
        "decay_vertices": int(summary.vertices),
        "trapped": int(summary.trapped),
        "untrapped": int(untrapped),
        "escaped_upstream": int(summary.escaped_upstream),
        "escaped_downstream": int(summary.escaped_downstream),
        "numerical_failures": int(summary.invalid),
        "field_domain_rejected_proposals": int(
            summary.metadata.get("field_domain_rejected_proposals", 0)
        ),
        "trapped_fraction": float(summary.trapped_fraction),
        "statistical_uncertainty": float(summary.statistical_uncertainty),
        "uncertainty_method": str(summary.metadata.get("uncertainty_method", "")),
        "seed": int(summary.seed),
        "result_schema_version": 5,
        "applied_door_voltage_v": float(run_configuration.definition.applied_voltage_v),
        "applied_mirror_voltage_v": float(run_configuration.definition.applied_voltage_v),
        "applied_central_electrode_voltage_v": 0.0,
        "calculated_on_axis_door_max_potential_v": diagnostic("on_axis_door_max_v"),
        "calculated_on_axis_door_max_z_mm": diagnostic("on_axis_door_max_z_mm"),
        "calculated_on_axis_center_potential_v": diagnostic("on_axis_well_center_v"),
        "calculated_on_axis_mirror_max_potential_v": diagnostic("on_axis_mirror_max_v"),
        "calculated_on_axis_mirror_max_z_mm": diagnostic("on_axis_mirror_max_z_mm"),
        "door_barrier_above_center_v": diagnostic("door_max_barrier_above_center_v"),
        "mirror_barrier_above_center_v": diagnostic("mirror_max_barrier_above_center_v"),
        "automatic_k_max_per_mm": potential_numerics.get("direct_quadrature_k_max_per_mm"),
        "automatic_previous_k_max_per_mm": potential_numerics.get(
            "direct_quadrature_previous_k_max_per_mm"
        ),
        "automatic_k_samples": potential_numerics.get("direct_quadrature_n_k"),
        "automatic_acceptance_tolerance_v": potential_numerics.get(
            "direct_quadrature_acceptance_tolerance_v"
        ),
        "automatic_max_successive_difference_v": potential_numerics.get(
            "direct_quadrature_max_successive_difference_v"
        ),
        "direct_vs_accelerated_max_difference_v": potential_numerics.get(
            "direct_vs_accelerated_max_abs_difference_v"
        ),
        "literal_i0_ratio_evaluation": potential_numerics.get("bessel_ratio_evaluation"),
        "magnetic_field_mode": str(summary.metadata.get("field_mode_used", "")),
        "magnetic_field_source": str(
            summary.metadata.get("field_source_used", calculated_field_source)
        ),
        "magnetic_field_files": "; ".join(
            str(value) for value in summary.metadata.get("field_input_names", [])
        ),
        "beam_mode": str(summary.metadata.get("beam_mode_used", "")),
        "beam_source": (
            beam_source_label
            if summary.metadata.get("beam_mode_used") == BeamMode.PROFILE.value
            else "line beam"
        ),
        "beam_file_name": str(summary.metadata.get("beam_input_name", "")),
        "beam_image_number": (
            int(summary.metadata["beam_tiff_frame_index"]) + 1
            if summary.metadata.get("beam_tiff_frame_index") is not None
            else None
        ),
        "beam_crop_pixels": (
            f"{beam_crop.get('x0')},{beam_crop.get('x1')},"
            f"{beam_crop.get('y0')},{beam_crop.get('y1')}"
            if beam_crop
            else ""
        ),
        "beam_background_rois_px": json.dumps(summary.metadata.get("beam_background_rois_px", [])),
        "beam_pixel_size_mm": float(pixel_size_mm),
        "beam_intensity_interpretation": (
            "raw stored intensity" if intensity_transform == "raw" else "stored value squared"
        ),
        "beam_background_method": background_mode,
        "beam_background_value": summary.metadata.get("beam_background"),
        "beam_background_plane_coefficients": summary.metadata.get(
            "beam_background_plane_coefficients"
        ),
        "beam_divergence_angle_rad": summary.metadata.get("applied_angle_rad", 0.0),
        "beam_reference_z_mm": beam_plane,
        "radius_limit_mm": summary.metadata.get("radius_limit_mm", 0.0),
        "excluded_probability": summary.metadata.get("excluded_probability", 0.0),
        "event_sampling": "Nachtmann recoil and radial beam PDFs; von Neumann rejection",
        "trajectory_integrator": "equal-time guiding-center RK4",
        "rk_time_step_cyclotron_periods": float(rk_multiplier),
        "maximum_trajectory_steps": int(max_field_steps),
        "field_domain_policy": source_domain_mode.value,
        "production_vector_batch_size": int(
            summary.metadata.get("production_batch_size", production_batch_size)
        ),
        "potential_radial_step_mm": float(
            potential_numerics.get("radial_step_mm", potential_radius_step)
        ),
        "potential_axial_step_mm": float(potential_numerics.get("axial_step_mm", potential_z_step)),
        "complete_event_archive_rows": int(detailed.event_archive_rows),
        "complete_event_archive_file": (
            Path(detailed.event_archive_path).name if detailed.event_archive_path else ""
        ),
        "elapsed_seconds": float(summary.metadata.get("elapsed_seconds", 0.0)),
    }


def record_result(
    detailed: DetailedSimulationResult,
    run_configuration: TrapConfiguration,
    model: MonteCarloCase,
    used_potential: ElectrostaticPotential,
    beam_fit: dict | None,
    operation: str,
    count: int,
    fixed_trapped: bool = False,
    source_profile=None,
) -> None:
    """Freeze effective inputs with the result before another point can change them."""
    summary = detailed.summary
    profile_used = model.beam_mode == BeamMode.PROFILE
    fit = (beam_fit or {}) if profile_used else {}
    crop = fit.get("crop", {})
    frame = int(crop.get("frame_index") or 0) + 1
    source = str(fit.get("name", "line beam"))
    image_hash = selected_beam_sha256() if profile_used else None
    image_id = f"{source} / frame {frame}" if profile_used else "None"
    if profile_used and beam_crop_mode.startswith("Use selected detected"):
        image_id += f" / region {int(_ss().get('beam_detected_region_index', 0)) + 1}"
    angle = float(divergence_value) if model.divergent_beam and profile_used else 0.0
    uniform = model.field_mode == FieldMode.UNIFORM
    field_id = f"Uniform {uniform_field_strength:.12g} T" if uniform else calculated_field_source
    field_hash = None if uniform else selected_field_sha256()
    coeff = fit.get("coefficients")
    summary.metadata.update(
        beam_input_name=source,
        beam_image_id=image_id,
        beam_sha256=image_hash,
        beam_mode_used=model.beam_mode.value,
        beam_crop=crop,
        beam_tiff_frame_index=frame - 1 if profile_used else None,
        beam_background=fit.get("background"),
        beam_background_rois_px=fit.get("background_rois_px", []),
        beam_background_plane_coefficients=None if coeff is None else np.asarray(coeff).tolist(),
        applied_angle_rad=angle,
        field_mode_used=model.field_mode.value,
        field_source_used=field_id,
        field_sha256=field_hash,
        seed_policy="Random" if draw_seed else "Fixed",
        batch_seed=seed,
        potential_numerics={
            **used_potential.metadata,
            **summary.metadata.get("potential_numerics", {}),
        },
    )
    if source_profile is not None:
        summary.metadata.update(
            radius_limit_mm=radius_limit, excluded_probability=source_profile.excluded_probability
        )
    if uniform:
        summary.metadata["field_input_names"] = [field_id]
    else:
        summary.metadata["field_input_names"] = mapped_field_names()
    history = _ss().setdefault("result_history", [])
    row = _history_row(detailed, run_configuration)
    well = well_geometry(run_configuration)
    stack = electrode_intervals(run_configuration)
    first = stack[run_configuration.door_start_electrode - 1]
    source_fields = {
        "record": len(history) + 1,
        "operation": operation,
        "beam_image_id": image_id,
        "angle_mrad": angle * 1000,
        "seed_policy": summary.metadata["seed_policy"],
        "batch_seed": seed,
        "rng": "NumPy default_rng (PCG64)",
        "seed": int(summary.seed),
        "trap": row["trap"],
        "requested_count": int(count),
        "target_kind": "trapped" if fixed_trapped else "vertices",
        "first_door_low_mm": first.low_mm,
        "first_door_high_mm": first.high_mm,
        "first_door_center_mm": (first.low_mm + first.high_mm) / 2,
        **{
            key: getattr(well, key)
            for key in (
                "door_low_mm",
                "door_high_mm",
                "central_low_mm",
                "central_high_mm",
                "mirror_low_mm",
                "mirror_high_mm",
                "center_mm",
            )
        },
        "well_low_mm": well.mirror_high_mm,
        "well_high_mm": well.door_low_mm,
        "minimum_grid_v": used_potential.metadata.get("minimum_v"),
        "maximum_grid_v": used_potential.metadata.get("maximum_v"),
    }
    row.update(
        centroid_x_px=source_profile.centroid_x_px if source_profile is not None else None,
        centroid_y_px=source_profile.centroid_y_px if source_profile is not None else None,
        sampled_radius_mm=float(source_profile.radius_mm[-1])
        if source_profile is not None
        else 0.0,
        beam_sha256=image_hash,
        field_sha256=field_hash,
        field_id=field_id,
        beam_background_method=background_mode if profile_used else "Not used",
        beam_image_number=frame if profile_used else None,
        version=APP_VERSION,
        result_schema_version=6,
        numerical_settings=json.dumps(used_potential.metadata, default=str),
        setup_json=configuration_json(),
        stack_json=json.dumps([asdict(part) for part in stack]),
        crop_json=json.dumps(crop, default=str),
    )
    if not profile_used:
        for key in ("beam_pixel_size_mm", "beam_intensity_interpretation", "beam_reference_z_mm"):
            row[key] = None
    lengths = run_configuration.electrode_lengths_mm
    gaps = run_configuration.separations_mm
    for number in range(1, len(stack) + 1):
        row[f"E{number}_mm"] = (
            lengths[number - 1]
            if lengths is not None
            else run_configuration.definition.electrode_length_mm
        )
        if number < len(stack):
            row[f"Gap{number}_mm"] = (
                gaps[number - 1] if gaps is not None else run_configuration.definition.separation_mm
            )
    history.append({**source_fields, **row})


def log_scan(summary, geometry, model, potential, fit, label, count, fixed=False, profile=None):
    record_result(
        DetailedSimulationResult(summary, pd.DataFrame()),
        geometry,
        model,
        potential,
        fit,
        label,
        count,
        fixed,
        profile,
    )


def result_history_frame() -> pd.DataFrame:
    history = _ss().get("result_history", [])
    return pd.DataFrame(history) if isinstance(history, list) else pd.DataFrame()


def six_decimal_display(frame: pd.DataFrame) -> pd.DataFrame:
    """Return a readable display table without hiding small potential probes.

    Statistical uncertainties retain the requested six decimal places.  A
    nonzero potential or barrier below ``1e-4 V`` uses scientific notation so a
    physically meaningful value such as ``3.8e-8 V`` is not displayed as zero.
    """
    display = frame.copy()
    for column in display.select_dtypes(include=["float"]).columns:
        is_potential = "potential" in column or "barrier" in column

        def formatted(value: float, *, potential_column: bool = is_potential) -> str:
            if pd.isna(value):
                return ""
            numeric = float(value)
            if potential_column and numeric != 0.0 and abs(numeric) < 1e-4:
                return f"{numeric:.9e}"
            return f"{numeric:.6f}"

        display[column] = display[column].map(formatted)
    return display


def format_potential_v(value: float) -> str:
    """Format volts without rounding a small nonzero diagnostic to zero."""
    numeric = float(value)
    return f"{numeric:.9e} V" if numeric != 0.0 and abs(numeric) < 1e-4 else f"{numeric:.6f} V"


def render_saved_results(*, key_prefix: str) -> None:
    history = result_history_frame()
    if history.empty:
        st.caption("No simulation results have been saved in this workspace yet.")
        return
    st.caption(
        "Each completed calculation adds a row, including ideal references. Save the log before closing this session. The setup JSON contains panel inputs. Individual columns describe the model actually run."
    )
    wide_df(six_decimal_display(history), height=330)
    c1, c2 = st.columns(2)
    with c1:
        st.download_button(
            "Download all saved results (CSV)",
            history.to_csv(index=False, float_format="%.17g"),
            file_name="proton_trap_simulation_results.csv",
            mime="text/csv",
            key=f"{key_prefix}_history_csv",
        )
    with c2:
        st.download_button(
            "Download all saved results (JSON)",
            history.to_json(orient="records", indent=2, double_precision=15),
            file_name="proton_trap_simulation_results.json",
            mime="application/json",
            key=f"{key_prefix}_history_json",
        )


# -----------------------------------------------------------------------------
# Page renderers
# -----------------------------------------------------------------------------
def physical_potential_scene(
    potential: ElectrostaticPotential,
    trap_configuration: TrapConfiguration,
) -> go.Figure:
    """Build a cylindrical cutaway of φ(x,y,z), electrodes, and physical gaps."""
    radius_limit = float(potential.radius_mm[-1])
    transverse = np.linspace(-radius_limit, radius_limit, 19)
    z_indices = np.linspace(
        0,
        potential.z_mm.size - 1,
        min(121, potential.z_mm.size),
        dtype=int,
    )
    z_values = potential.z_mm[np.unique(z_indices)]
    xx, yy, zz = np.meshgrid(transverse, transverse, z_values, indexing="ij")
    cylindrical_radius = np.hypot(xx, yy)
    inside = cylindrical_radius <= radius_limit
    points = np.column_stack((xx[inside], yy[inside], zz[inside]))
    values = np.asarray(potential.value_v(points), dtype=float)
    voltage = float(trap_configuration.definition.applied_voltage_v)
    color_max = max(voltage, float(np.nanmax(values)), 1.0)

    figure = go.Figure()
    figure.add_trace(
        go.Volume(
            x=points[:, 0],
            y=points[:, 1],
            z=points[:, 2],
            value=values,
            isomin=max(0.0, float(np.nanpercentile(values, 5))),
            isomax=color_max,
            opacity=0.055,
            surface_count=12,
            colorscale="Turbo",
            cmin=0.0,
            cmax=color_max,
            colorbar=dict(title="φ (V)", len=0.72),
            caps=dict(x_show=False, y_show=False, z_show=False),
            name="Potential volume",
            hovertemplate="x=%{x:.2f} mm<br>y=%{y:.2f} mm<br>z=%{z:.2f} mm<br>φ=%{value:.3f} V<extra></extra>",
        )
    )

    # A central cut plane makes the potential readable even when the translucent
    # volume is viewed from the side.
    slice_x, slice_z = np.meshgrid(transverse, z_values, indexing="ij")
    slice_points = np.column_stack((slice_x.ravel(), np.zeros(slice_x.size), slice_z.ravel()))
    slice_phi = np.asarray(potential.value_v(slice_points), dtype=float).reshape(slice_x.shape)
    figure.add_trace(
        go.Surface(
            x=slice_x,
            y=np.zeros_like(slice_x),
            z=slice_z,
            surfacecolor=slice_phi,
            colorscale="Turbo",
            cmin=0.0,
            cmax=color_max,
            opacity=0.72,
            showscale=False,
            name="Axial cut plane",
            hovertemplate="x=%{x:.2f} mm<br>z=%{z:.2f} mm<br>φ=%{surfacecolor:.3f} V<extra></extra>",
        )
    )

    theta = np.linspace(0.0, 2.0 * np.pi, 49)
    shell_radius = trap_configuration.definition.inner_radius_mm
    door_count = trap_configuration.definition.door_electrodes
    door_indices = set(
        range(
            trap_configuration.door_start_electrode,
            trap_configuration.door_start_electrode + door_count,
        )
    )
    central_start = trap_configuration.door_start_electrode + door_count
    central_indices = set(
        range(central_start, central_start + trap_configuration.central_electrodes)
    )
    mirror_start = central_start + trap_configuration.central_electrodes
    mirror_indices = set(range(mirror_start, mirror_start + door_count))
    for interval in electrode_intervals(trap_configuration):
        powered = interval.index in door_indices or interval.index in mirror_indices
        role = (
            "Door (powered)"
            if interval.index in door_indices
            else "Mirror (powered)"
            if interval.index in mirror_indices
            else "Central (grounded)"
            if interval.index in central_indices
            else "Unused (grounded)"
        )
        boundary_value = voltage if powered else 0.0
        cylinder_z = np.vstack(
            (
                np.full(theta.size, interval.low_mm),
                np.full(theta.size, interval.high_mm),
            )
        )
        cylinder_x = np.vstack((shell_radius * np.cos(theta),) * 2)
        cylinder_y = np.vstack((shell_radius * np.sin(theta),) * 2)
        hover = np.full(
            cylinder_z.shape,
            f"Electrode {interval.index}<br>{role}<br>z={interval.low_mm:.3f}–{interval.high_mm:.3f} mm",
            dtype=object,
        )
        figure.add_trace(
            go.Surface(
                x=cylinder_x,
                y=cylinder_y,
                z=cylinder_z,
                surfacecolor=np.full(cylinder_z.shape, boundary_value),
                colorscale="Turbo",
                cmin=0.0,
                cmax=color_max,
                opacity=0.34 if powered else 0.20,
                showscale=False,
                name=f"Electrode {interval.index}",
                text=hover,
                hovertemplate="%{text}<extra></extra>",
            )
        )

    figure.update_layout(
        title=(
            f"{trap_configuration.definition.kind.label} cylindrical potential, "
            "electrodes, and spacer gaps"
        ),
        height=760,
        scene=dict(
            xaxis_title="x (mm)",
            yaxis_title="y (mm)",
            zaxis_title="magnet z (mm)",
            aspectmode="manual",
            aspectratio=dict(x=1.0, y=1.0, z=4.0),
            camera=dict(eye=dict(x=1.55, y=1.45, z=0.85)),
        ),
        legend=dict(orientation="h"),
    )
    return figure


def render_learning_center() -> None:
    """Five-minute conceptual guide tied to the active scientific configuration."""
    groups = electrode_groups(configuration)
    st.subheader("How the simulation works")
    st.caption(
        "A short, generalized guide to the physical model, numerical procedure, "
        "classification rule, assumptions, and evidence produced by this platform."
    )

    st.markdown("### The physical story")
    st.markdown(
        "A source beam crosses a cylindrical stack of conducting ring electrodes inside an "
        "axial magnetic field. A decay event creates a recoil proton with a sampled birth "
        "position, kinetic energy, and isotropic direction. Powered end electrodes form the "
        "electrostatic barriers; grounded electrodes define the central storage region. The "
        "magnetic field guides the proton through the trap while the electrostatic potential "
        "and magnetic-moment term determine whether its parallel motion turns around."
    )

    c1, c2, c3 = st.columns(3)
    c1.metric("Active trap", definition.kind.label)
    c2.metric(
        "Active grouping",
        f"{definition.door_electrodes}-{configuration.central_electrodes}-{definition.door_electrodes}",
    )
    c3.metric("Electrode voltage", f"{definition.applied_voltage_v:.3f} V")
    st.info(
        f"Door electrodes: {list(groups.door)} · grounded central electrodes: "
        f"{list(groups.central)} · mirror electrodes: {list(groups.mirror)}. "
        f"The active open storage region is z={well.central_low_mm:.3f}–"
        f"{well.central_high_mm:.3f} mm in the magnet coordinate system."
    )

    st.markdown("### From inputs to a trapping decision")
    steps = pd.DataFrame(
        [
            (
                "1",
                "Geometry",
                "Construct every electrode and spacer interval from the selected nominal, published, or user-supplied dimensions.",
            ),
            (
                "2",
                "Electrostatic field",
                "Evaluate the axisymmetric Bertram integral directly and interpolate φ(r,z) only inside the declared domain.",
            ),
            (
                "3",
                "Magnetic field",
                "Load a regular three-dimensional field grid, verify units and coverage, and interpolate Bx, By, Bz without extrapolation.",
            ),
            (
                "4",
                "Source model",
                "Sample birth z, beam radius, azimuth, Nachtmann recoil energy, and an isotropic velocity direction.",
            ),
            (
                "5",
                "Guiding center",
                "Initialize the cyclotron guiding center and conserve total energy and the first adiabatic invariant.",
            ),
            (
                "6",
                "RK4 transport",
                "Advance the guiding center along the local magnetic-field direction with equal-time fourth-order Runge–Kutta coefficients.",
            ),
            (
                "7",
                "Classification",
                "Call a proton trapped only after verified turning points at both physical ends; domain or step-limit failures remain numerical failures.",
            ),
            (
                "8",
                "Statistics",
                "Report an uncertainty matched to the stopping rule and keep the historical source-count convention separately for reproduction.",
            ),
        ],
        columns=["Step", "Stage", "What is calculated"],
    )
    wide_df(steps, height=390)

    st.markdown("### Core equations")
    q1, q2 = st.columns(2)
    with q1:
        st.latex(r"\Phi(r,z)=V_0\,\sum_j c_j\,B(r,z-z_j)")
        st.caption(
            "The complete Bertram function B(r,z) is evaluated through its convergent residue identity. "
            "Grounded central electrodes impose φ=0 at their cylindrical surfaces; finite "
            "finite powered-end boundaries can give a small, physical nonzero potential on axis."
        )
        st.latex(r"\mu=\frac{m v_\perp^2}{2B}=\mathrm{constant}")
    with q2:
        st.latex(r"E=\tfrac12m v_\parallel^2+\mu B+q\Phi=\mathrm{constant}")
        st.latex(r"\mathbf R_{gc}=\mathbf r+\frac{m(\mathbf v\times\mathbf B)}{qB^2}")
        st.caption(
            "The vector guiding-center expression is quadrant safe. The microscopic "
            "cyclotron helix is averaged out; the moving object in the 3-D view is the "
            "guiding center, not the instantaneous proton position."
        )

    st.markdown("### What is included—and what is not")
    included, excluded = st.columns(2)
    with included:
        st.markdown(
            "**Included**\n\n"
            "- Segmented cylindrical electrode geometry and physical gaps\n"
            "- Complete Bertram electrostatic potential\n"
            "- Uniform or tabulated three-dimensional magnetic fields\n"
            "- Image-derived or line source beams, with optional divergence\n"
            "- Nachtmann recoil spectrum and von Neumann rejection sampling\n"
            "- Guiding-center RK4 transport and numerical-quality diagnostics"
        )
    with excluded:
        st.markdown(
            "**Outside the present model**\n\n"
            "- Full cyclotron-orbit integration\n"
            "- Space charge and proton–proton interactions\n"
            "- Gas collisions, scattering, and material interactions\n"
            "- Arbitrary non-axisymmetric electrostatic structures\n"
            "- Field or potential extrapolation beyond supplied data\n"
            "- Experimental validation when only synthetic inputs are selected"
        )

    st.markdown("### Scientific interpretation")
    st.markdown(
        "A green software check means the declared numerical invariants pass. A scientific "
        "claim still requires approved inputs, convergence studies, production statistics, "
        "and experiment-specific review. Open **Read how the simulation works** for the complete "
        "derivation and references."
    )


def render_overview() -> None:
    from bl2_trap.geometry import electrode_groups

    case = current_case()
    cfg = configuration_for_case(configuration, case)
    groups = electrode_groups(cfg)
    intervals = electrode_intervals(cfg)
    start = intervals[-1].low_mm
    scale = 900 / (intervals[0].high_mm - start)
    parts = []
    for seg in intervals:
        x = 50 + (seg.low_mm - start) * scale
        w = seg.length_mm * scale
        color = (
            "#00847a"
            if seg.index in groups.door
            else "#ce6d28"
            if seg.index in groups.mirror
            else "#3d6586"
            if seg.index in groups.central
            else "#d8e2e8"
        )
        for y in (61, 139):
            parts.append(
                f'<rect x="{x:.3f}" y="{y}" width="{w:.3f}" height="24" rx="3" fill="{color}"/>'
            )
        if w > 15:
            parts.append(f'<text x="{x + w / 2}" y="48" text-anchor="middle">{seg.index}</text>')
    st.markdown(
        f"""<div style="background:white;margin-bottom:1rem;border:1px solid #dde6ed;padding:1.1rem;border-radius:14px">
<b style="color:#173750">{definition.kind.label} &nbsp; / &nbsp; Electrode layout</b>
<svg viewBox="0 0 1000 215" role="img" aria-label="Electrode positions along the beam axis" style="width:100%;font:15px sans-serif;fill:#486278">
<path d="M50 112H950" stroke="#9fb5c2" stroke-dasharray="6 5"/>
{"".join(parts)}
<text x="50" y="199">Downstream &nbsp; {start:.2f} mm</text><text x="500" y="199" text-anchor="middle">Axial position z (mm)</text>
<text x="950" y="199" text-anchor="end">Upstream &nbsp; {intervals[0].high_mm:.2f} mm</text></svg>
<div style="display:flex;gap:1.5rem;justify-content:center;font-size:.9rem;flex-wrap:wrap">
<b style="color:#b85310">Mirror</b><b style="color:#3d6586">Center</b><b style="color:#00776f">Door</b><span>Gray segments are outside the selected well.</span></div></div>""",
        unsafe_allow_html=True,
    )
    a, b, c, d = st.columns(4)
    a.metric("Configuration", f"{len(groups.door)}-{len(groups.central)}-{len(groups.mirror)}")
    b.metric("Bias", f"{definition.applied_voltage_v:g} V")
    c.metric("Bore radius", f"{definition.inner_radius_mm:g} mm")
    d.metric("First door", str(groups.door[0]))
    st.markdown("### Current run")
    st.write(
        f"{case.field_mode.value.title()} field, {case.beam_mode.value} beam, {case.length_mode.value} lengths. "
        + ("Beam divergence enabled." if case.divergent_beam else "")
    )
    st.caption(
        "Start in Monte Carlo for a single run. Use Scans & corrections to change the trap length or move the well. Open Rate ratios to apply the factors to your measurements."
    )
    st.download_button(
        "Save run settings", configuration_json(), "trap_settings.json", "application/json"
    )

    detailed = _ss().get("last_detailed")
    if isinstance(detailed, DetailedSimulationResult):
        summary = detailed.summary
        st.markdown("### Latest simulation result")
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Decay vertices", f"{summary.vertices:,}")
        m2.metric("Trapped", f"{summary.trapped:,}")
        m3.metric("Untrapped", f"{summary.escaped_upstream + summary.escaped_downstream:,}")
        m4.metric("Trapped fraction", f"{summary.trapped_fraction:.6f}")
        st.caption(
            f"Statistical uncertainty: {summary.statistical_uncertainty:.6f} · "
            f"numerical-quality failures: {summary.invalid:,}"
        )
        if not detailed.events.empty:
            events = detailed.events
            result_configuration = _ss().get("last_run_configuration")
            if not isinstance(result_configuration, TrapConfiguration):
                result_configuration = configuration
            result_case = _ss().get("last_run_case")
            if not isinstance(result_case, MonteCarloCase):
                result_case = current_case()
            result_profile = _ss().get("last_run_profile")
            result_settings = _ss().get("last_run_settings")
            if not isinstance(result_settings, SimulationSettings):
                result_settings = settings_for()
            source_histograms = summary.metadata.get("source_diagnostic_histograms", {})
            if not isinstance(source_histograms, dict):
                source_histograms = {}
            st.caption(
                f"Spatial Figure 5.14-style diagnostics use {len(events):,} actual retained "
                "events. The metrics and source-distribution histograms use the full "
                f"{summary.vertices:,}-vertex production population."
            )
            p1, p2 = st.columns(2)
            with p1:
                wide_plot(event_rz_figure(events, result_configuration), key="overview_result_rz")
            with p2:
                wide_plot(event_xy_figure(events), key="overview_result_xy")
            p1, p2 = st.columns(2)
            with p1:
                wide_plot(
                    event_energy_histogram(
                        events,
                        spectrum=_chapter5_recoil_spectrum_cached(),
                        observed_edges_ev=np.asarray(
                            source_histograms.get("energy_edges_ev"), dtype=float
                        )
                        if source_histograms.get("energy_edges_ev") is not None
                        else None,
                        observed_counts=np.asarray(
                            source_histograms.get("energy_counts"), dtype=float
                        )
                        if source_histograms.get("energy_counts") is not None
                        else None,
                    ),
                    key="overview_result_energy",
                )
            with p2:
                wide_plot(
                    event_radius_histogram(
                        events,
                        profile=result_profile if isinstance(result_profile, BeamProfile) else None,
                        divergent=result_case.divergent_beam,
                        upstream_radius_mm=result_settings.upstream_radius_mm,
                        divergence_angle_rad=result_settings.divergence_angle_rad,
                        upstream_z_mm=result_settings.reference_z_upstream_mm,
                        z_min_mm=result_settings.z_min_mm,
                        z_max_mm=result_settings.z_max_mm,
                        observed_edges_mm=np.asarray(
                            source_histograms.get("radius_edges_mm"), dtype=float
                        )
                        if source_histograms.get("radius_edges_mm") is not None
                        else None,
                        observed_counts=np.asarray(
                            source_histograms.get("radius_counts"), dtype=float
                        )
                        if source_histograms.get("radius_counts") is not None
                        else None,
                    ),
                    key="overview_result_radius",
                )

    st.markdown("### Saved configuration results")
    st.caption(
        "Each completed run is appended as one row with trap, configuration, case, counts, "
        "fraction, six-decimal uncertainty, sources, seed, and numerical-quality audit fields."
    )
    render_saved_results(key_prefix="overview")

    if (
        REFERENCE_TABLES_AVAILABLE
        and recipe_mode == PRESET_SCENARIO
        and simulation_field_choice == SCENARIO_FIELD_OPTION
    ):
        reference_expander = st.expander(
            "Private reference correction-factor verification", expanded=False
        )
    else:
        reference_expander = None

    if reference_expander is not None:
        with reference_expander:
            trap_label = "mark_ii" if definition.kind is TrapKind.MARK_II else "mark_iii"
            verification = validate_reported_corrections(trap_label)
            st.caption(
                "The private build recomputes each archived correction from the integer "
                "trapped/vertex counts; stored values are regression evidence, not live inputs."
            )
            v1, v2 = st.columns(2)
            v1.metric(
                "Largest factor discrepancy",
                f"{float(verification['absolute_difference'].max()):.6f}",
            )
            v2.metric(
                "Largest uncertainty discrepancy",
                f"{float(verification['uncertainty_absolute_difference'].max()):.6f}",
            )
            wide_df(six_decimal_display(verification))
            if definition.kind is TrapKind.MARK_II:
                st.markdown("#### Historical Nico et al. (2005) cross-check")
                st.caption(
                    "Nico Table VIII is a historical benchmark, not an equality target for "
                    "a different field and source model."
                )
                wide_df(six_decimal_display(compare_mark_ii_with_nico_2005()))


def render_potential() -> None:
    st.subheader("Electrostatic potential laboratory")
    st.caption(
        "Reproduces the Bertram-function potential workflow while allowing arbitrary validated geometry, voltage, resolution, and plotting range."
    )
    potential = active_potential()
    c1, c2, c3 = st.columns(3)
    c1.metric("Potential method", "Direct Bertram · auto-verified")
    c2.metric("Grid", f"{potential.radius_mm.size} × {potential.z_mm.size}")
    c3.metric("Interpolation radius", f"0–{potential.radius_mm[-1]:.2f} mm")

    exact_probes = potential_diagnostics(
        well,
        definition.inner_radius_mm,
        definition.applied_voltage_v,
        settings=BertramSeriesSettings(bertram_series_modes, bertram_chunk_size),
    )
    center_phi = exact_probes.on_axis_well_center_v
    central_surface_points = np.array(
        [
            0.5 * (well.central_low_mm + well.center_mm),
            well.center_mm,
            0.5 * (well.center_mm + well.central_high_mm),
        ]
    )
    central_boundary = boundary_potential_v(
        central_surface_points, well, definition.applied_voltage_v
    )
    p1, p2, p3 = st.columns(3)
    p1.metric("Grounded central surface", f"{float(np.max(np.abs(central_boundary))):.6f} V")
    p2.metric("On-axis potential at well center", format_potential_v(center_phi))
    p3.metric(
        "Center / end voltage",
        f"{100.0 * center_phi / max(definition.applied_voltage_v, 1e-15):.6f}%",
    )
    st.caption(
        "The central electrode surfaces are exactly grounded by the boundary condition. "
        "The axial point is in vacuum, not on that surface, so the finite powered-end boundary "
        "can make it nonzero. Nominal Mark II 3-3-3 evaluates to 2.422006 V; 3-9-3 evaluates "
        "to about 0.000015 V at 800 V. The displayed absolute potential is never clipped "
        "or silently re-referenced."
    )
    st.markdown("#### Boundary voltage, bore potential, and effective barrier")
    probe_frame = pd.DataFrame(
        [
            {
                "region": "Mirror on-axis maximum",
                "axis_z_mm": exact_probes.on_axis_mirror_max_z_mm,
                "applied_surface_voltage_V": exact_probes.applied_voltage_v,
                "ideal_square_well_axis_V": exact_probes.ideal_square_well_mirror_v,
                "calculated_complete_Bertram_V": exact_probes.on_axis_mirror_max_v,
                "direct_Bertram_integral_V": exact_probes.direct_integral_mirror_max_v,
                "direct_minus_complete_V": (
                    exact_probes.direct_integral_mirror_max_v - exact_probes.on_axis_mirror_max_v
                ),
                "barrier_above_well_center_V": (exact_probes.mirror_max_barrier_above_center_v),
            },
            {
                "region": "Grounded well center",
                "axis_z_mm": exact_probes.well_center_mm,
                "applied_surface_voltage_V": exact_probes.central_surface_boundary_v,
                "ideal_square_well_axis_V": exact_probes.ideal_square_well_center_v,
                "calculated_complete_Bertram_V": exact_probes.on_axis_well_center_v,
                "direct_Bertram_integral_V": exact_probes.direct_integral_well_center_v,
                "direct_minus_complete_V": (
                    exact_probes.direct_integral_well_center_v - exact_probes.on_axis_well_center_v
                ),
                "barrier_above_well_center_V": 0.0,
            },
            {
                "region": "Door on-axis maximum",
                "axis_z_mm": exact_probes.on_axis_door_max_z_mm,
                "applied_surface_voltage_V": exact_probes.applied_voltage_v,
                "ideal_square_well_axis_V": exact_probes.ideal_square_well_door_v,
                "calculated_complete_Bertram_V": exact_probes.on_axis_door_max_v,
                "direct_Bertram_integral_V": exact_probes.direct_integral_door_max_v,
                "direct_minus_complete_V": (
                    exact_probes.direct_integral_door_max_v - exact_probes.on_axis_door_max_v
                ),
                "barrier_above_well_center_V": exact_probes.door_max_barrier_above_center_v,
            },
        ]
    )
    wide_df(six_decimal_display(probe_frame), height=180)
    st.caption(
        "Applied voltage is the cylindrical electrode-surface boundary; the ideal column is "
        "the square-well reference. The literal four-term I₀ Bertram integral selected "
        f"k maximum = {exact_probes.direct_integral_k_max_per_mm:.3f} mm⁻¹ after comparison "
        f"with {exact_probes.direct_integral_previous_k_max_per_mm:.3f} mm⁻¹ and used "
        f"{int(exact_probes.direct_integral_k_samples):,} samples. The accelerated full-grid "
        "evaluation is accepted only after agreeing with that governing equation."
    )
    with st.expander("Numerical verification used for this potential grid", expanded=False):
        verification_rows = [
            ("Governing integral", potential.metadata.get("governing_bertram_function")),
            ("Potential equation", potential.metadata.get("governing_potential_equation")),
            ("I₀ ratio evaluation", potential.metadata.get("bessel_ratio_evaluation")),
            (
                "Selected grid-check k maximum (mm⁻¹)",
                potential.metadata.get("direct_quadrature_k_max_per_mm"),
            ),
            (
                "Previous tested k maximum (mm⁻¹)",
                potential.metadata.get("direct_quadrature_previous_k_max_per_mm"),
            ),
            ("Direct quadrature samples", potential.metadata.get("direct_quadrature_n_k")),
            (
                "Acceptance tolerance (V)",
                potential.metadata.get("direct_quadrature_acceptance_tolerance_v"),
            ),
            (
                "Maximum successive direct change (V)",
                potential.metadata.get("direct_quadrature_max_successive_difference_v"),
            ),
            (
                "Maximum direct/accelerated difference (V)",
                potential.metadata.get("direct_vs_accelerated_max_abs_difference_v"),
            ),
            ("Potential clipping or forced zero", "No"),
        ]
        wide_df(pd.DataFrame(verification_rows, columns=["quantity", "value"]), height=390)

    st.markdown("### Physical 3-D cylindrical view")
    st.caption(
        "Potential is encoded by color inside the trap. The translucent circular shells are "
        "the individual electrodes; the open axial spaces between shells are the physical spacer gaps."
    )
    wide_plot(
        physical_potential_scene(potential, configuration),
        key="potential_physical_3d",
    )

    st.markdown("### Two-dimensional potential map")
    wide_plot(
        potential_surface_figure(potential.radius_mm, potential.z_mm, potential.potential_grid_v),
        key="potential_heatmap",
    )

    rr, zz = np.meshgrid(
        potential.radius_mm[:: max(1, potential.radius_mm.size // 45)],
        potential.z_mm[:: max(1, potential.z_mm.size // 180)],
        indexing="ij",
    )
    grid = potential.potential_grid_v[
        :: max(1, potential.radius_mm.size // 45), :: max(1, potential.z_mm.size // 180)
    ]
    surface = go.Figure(
        go.Surface(x=zz, y=rr, z=grid, colorscale="Turbo", colorbar=dict(title="φ (V)"))
    )
    surface.update_layout(
        title="Mathematical surface: potential height φ(r,z)",
        scene=dict(xaxis_title="z (mm)", yaxis_title="r (mm)", zaxis_title="φ (V)"),
        height=650,
    )
    wide_plot(surface, key="potential_3d")

    radii_text = st.text_input(
        "Potential-curve radii (mm, comma separated)",
        value=f"0,3,6,9,{min(11.0, potential.radius_mm[-1]):g}",
        help="Enter any radii inside the interpolation domain; this replaces the fixed radius menu of the earlier dashboard.",
        key="potential_curve_radii",
    )
    try:
        radii = [float(item.strip()) for item in radii_text.split(",") if item.strip()]
    except ValueError as exc:
        raise ValueError("Potential-curve radii must be comma-separated numbers") from exc
    fig = go.Figure()
    valid_radii = sorted(set(float(v) for v in radii if 0.0 <= float(v) <= potential.radius_mm[-1]))
    if not valid_radii:
        raise ValueError(
            f"Enter at least one potential-curve radius between 0 and {potential.radius_mm[-1]:.3f} mm"
        )
    for r in valid_radii:
        points = np.column_stack(
            (np.full(potential.z_mm.size, r), np.zeros(potential.z_mm.size), potential.z_mm)
        )
        fig.add_trace(
            go.Scatter(
                x=potential.z_mm, y=potential.value_v(points), mode="lines", name=f"r={r:g} mm"
            )
        )
    fig.add_vrect(
        x0=well.mirror_low_mm,
        x1=well.mirror_high_mm,
        fillcolor="rgba(239,131,84,.12)",
        line_width=0,
        annotation_text="Mirror",
    )
    fig.add_vrect(
        x0=well.door_low_mm,
        x1=well.door_high_mm,
        fillcolor="rgba(239,131,84,.12)",
        line_width=0,
        annotation_text="Door",
    )
    fig.update_layout(
        title="Potential versus magnet z",
        xaxis_title="z (mm)",
        yaxis_title="φ (V)",
        hovermode="x unified",
    )
    wide_plot(fig, key="potential_curves")

    st.markdown("#### Point probe — the same φ(r,z) interpolation used by transport")
    p1, p2, p3 = st.columns([1, 1, 1.25])
    probe_r = float(
        p1.number_input(
            "Probe radius r (mm)",
            min_value=0.0,
            max_value=float(potential.radius_mm[-1]),
            value=min(3.0, float(potential.radius_mm[-1])),
            step=0.1,
            key="potential_probe_r",
        )
    )
    probe_z = float(
        p2.number_input(
            "Probe magnet z (mm)",
            min_value=float(potential.z_mm[0]),
            max_value=float(potential.z_mm[-1]),
            value=float(np.clip(well.center_mm, potential.z_mm[0], potential.z_mm[-1])),
            step=0.5,
            key="potential_probe_z",
        )
    )
    probe_phi = float(potential.value_v(np.array([probe_r, 0.0, probe_z], dtype=float)))
    p3.metric("Interpolated electrostatic potential", f"{probe_phi:.6f} V")

    st.markdown("#### Electrode geometry used in this calculation")
    intervals = electrode_intervals(configuration)
    interval_frame = pd.DataFrame(
        [
            {
                "electrode": item.index,
                "z_low_mm": item.low_mm,
                "z_high_mm": item.high_mm,
                "length_mm": item.length_mm,
                "gap_after_mm": (
                    item.low_mm - intervals[index + 1].high_mm
                    if index + 1 < len(intervals)
                    else np.nan
                ),
            }
            for index, item in enumerate(intervals)
        ]
    )
    wide_df(interval_frame, height=300)
    d1, d2 = well.door_width_mm, well.mirror_width_mm
    central_open = 2.0 * well.half_width_mm
    m1, m2, m3 = st.columns(3)
    m1.metric("Door thickness d₁", f"{d1:.6f} mm")
    m2.metric("Mirror thickness d₂", f"{d2:.6f} mm")
    m3.metric("Central open region 2ℓ", f"{central_open:.6f} mm")
    st.caption(
        "For individual dimensions, d₁ and d₂ sum the electrodes and internal spacers "
        "inside each powered end group. The central open region is measured between the "
        "inner faces of the mirror and door and therefore includes both adjacent spacer gaps."
    )

    st.markdown("#### Independent Bertram-equation verification")
    st.caption(
        "This check is performed automatically before the potential enters the cache. It "
        "compares the literal I₀(kr)/I₀(kR) integral at several radii and axial positions "
        "with the accelerated full-grid solution. A failed check prevents simulation."
    )
    v1, v2, v3 = st.columns(3)
    v1.metric(
        "Auto-selected k maximum",
        f"{float(potential.metadata['direct_quadrature_k_max_per_mm']):.3f} mm⁻¹",
    )
    v2.metric(
        "Literal-integral samples",
        f"{int(potential.metadata['direct_quadrature_n_k']):,}",
    )
    v3.metric(
        "Maximum verification difference",
        format_potential_v(float(potential.metadata["direct_vs_accelerated_max_abs_difference_v"])),
    )

    st.markdown("#### User-selected k-maximum sensitivity")
    st.caption(
        "This audit evaluates the literal I₀ Bertram integral with your finite cutoff at the "
        "automatically converged mirror-maximum, well-center, and door-maximum coordinates. "
        "The probe locations and a fixed policy of at least 1,024 intervals plus 8,192 intervals per mm⁻¹ are held fixed, so differences isolate "
        "cutoff truncation. These values do not replace the production potential."
    )
    sensitivity_identity = hashlib.sha256(
        json.dumps(
            {
                "trap": definition.kind.value,
                "groups": electrode_groups(configuration).label,
                "well": asdict(well),
                "radius": definition.inner_radius_mm,
                "voltage": definition.applied_voltage_v,
            },
            sort_keys=True,
            default=str,
        ).encode("utf-8")
    ).hexdigest()[:16]
    s1, s2 = st.columns([1.0, 1.0])
    evaluate_cutoff = s1.button(
        f"Evaluate k maximum = {manual_sensitivity_kmax:.6g} mm⁻¹",
        key="evaluate_manual_kmax",
        type="primary",
    )
    clear_cutoffs = s2.button("Clear sensitivity table", key="clear_manual_kmax")
    if clear_cutoffs:
        _ss()["kmax_sensitivity_rows"] = []
    if evaluate_cutoff:
        fixed_probe = fixed_kmax_region_probe(
            well,
            definition.inner_radius_mm,
            definition.applied_voltage_v,
            k_max_per_mm=manual_sensitivity_kmax,
            mirror_probe_z_mm=exact_probes.on_axis_mirror_max_z_mm,
            door_probe_z_mm=exact_probes.on_axis_door_max_z_mm,
        )
        row = {
            "configuration_id": sensitivity_identity,
            "k_max_per_mm": fixed_probe.k_max_per_mm,
            "k_samples": fixed_probe.n_k,
            "mirror_probe_z_mm": fixed_probe.mirror_probe_z_mm,
            "mirror_potential_v": fixed_probe.mirror_probe_potential_v,
            "mirror_minus_auto_v": (
                fixed_probe.mirror_probe_potential_v - exact_probes.on_axis_mirror_max_v
            ),
            "well_center_z_mm": fixed_probe.well_center_z_mm,
            "well_center_potential_v": fixed_probe.well_center_potential_v,
            "center_minus_auto_v": (
                fixed_probe.well_center_potential_v - exact_probes.on_axis_well_center_v
            ),
            "door_probe_z_mm": fixed_probe.door_probe_z_mm,
            "door_potential_v": fixed_probe.door_probe_potential_v,
            "door_minus_auto_v": (
                fixed_probe.door_probe_potential_v - exact_probes.on_axis_door_max_v
            ),
            "i0_ratio_evaluation": fixed_probe.bessel_ratio_evaluation,
        }
        stored = [
            item
            for item in list(_ss().get("kmax_sensitivity_rows", []))
            if not (
                item.get("configuration_id") == sensitivity_identity
                and np.isclose(float(item.get("k_max_per_mm", np.nan)), manual_sensitivity_kmax)
            )
        ]
        stored.append(row)
        _ss()["kmax_sensitivity_rows"] = stored[-100:]
    sensitivity_rows = [
        item
        for item in list(_ss().get("kmax_sensitivity_rows", []))
        if item.get("configuration_id") == sensitivity_identity
    ]
    if sensitivity_rows:
        sensitivity_frame = pd.DataFrame(sensitivity_rows).sort_values("k_max_per_mm")
        display_sensitivity = sensitivity_frame.drop(columns=["configuration_id"])
        wide_df(six_decimal_display(display_sensitivity), height=260)
        sensitivity_plot = go.Figure()
        for column, label in (
            ("mirror_potential_v", "Mirror at converged maximum z"),
            ("well_center_potential_v", "Well center"),
            ("door_potential_v", "Door at converged maximum z"),
        ):
            sensitivity_plot.add_trace(
                go.Scatter(
                    x=sensitivity_frame["k_max_per_mm"],
                    y=sensitivity_frame[column],
                    mode="lines+markers",
                    name=label,
                )
            )
        sensitivity_plot.update_layout(
            title="Finite-cutoff sensitivity of literal Bertram probes",
            xaxis_title="k maximum (mm⁻¹)",
            yaxis_title="Potential (V)",
        )
        wide_plot(sensitivity_plot, key="manual_kmax_sensitivity_plot")
        st.download_button(
            "Download k-maximum sensitivity CSV",
            display_sensitivity.to_csv(index=False, float_format="%.12g"),
            file_name="bertram_kmax_sensitivity.csv",
            mime="text/csv",
            key="manual_kmax_download",
        )


def render_field() -> None:
    st.subheader("Magnetic-field laboratory")
    case = current_case()
    field = active_field(case)
    if isinstance(field, UniformMagneticField):
        st.info(
            f"The active simulation field is uniform axial B = {field.strength_t:.6f} T. "
            "Choose 'Use selected calculated-field dataset' in Magnetic field controls to "
            "bind the private, synthetic, or uploaded grid to plots and transport."
        )
    z = np.linspace(sim_z_min, sim_z_max, 401)
    points = np.column_stack((np.zeros_like(z), np.zeros_like(z), z))
    axis = np.asarray(field.magnitude_t(points), dtype=float)
    wide_plot(magnetic_axis_figure(z, axis), key="field_axis")

    y_line_text = st.text_input(
        "Transverse y values for Bx/By/Bz plots (mm, comma separated)",
        value="0" if isinstance(field, UniformMagneticField) else "0,2,4,6,8",
        key="field_component_y_values",
    )
    try:
        y_lines = [float(item.strip()) for item in y_line_text.split(",") if item.strip()]
    except ValueError as exc:
        raise ValueError("B-component y values must be comma-separated numbers") from exc
    if not y_lines:
        y_lines = [0.0]
    wide_plot(
        magnetic_components_figure(
            field,
            y_values_mm=y_lines,
            z_min_mm=sim_z_min,
            z_max_mm=sim_z_max,
        ),
        key="field_components",
    )

    st.markdown("### 3-D magnetic field lines")
    c1, c2, c3, c4 = st.columns(4)
    grid_size = int(c1.slider("Field-line start grid", 1, 9, 5, 2))
    transverse_limit = max(0.05, definition.inner_radius_mm * 0.95)
    transverse = float(
        c2.number_input(
            "Transverse extent (mm)",
            min_value=0.01,
            max_value=float(transverse_limit),
            value=float(min(6.0, transverse_limit)),
            step=float(min(0.5, max(0.01, transverse_limit / 10.0))),
        )
    )
    line_step = float(
        c3.select_slider("Field-line RK4 Δz (mm)", [2.0, 1.0, 0.5, 0.25, 0.1], value=1.0)
    )
    line_start_z = float(
        c4.number_input(
            "Field-line start z (mm)",
            min_value=float(sim_z_min),
            max_value=float(sim_z_max),
            value=float(0.5 * (sim_z_min + sim_z_max)),
            step=1.0,
        )
    )
    with st.spinner("Tracing B-field lines…"):
        paths = field_line_bundle(
            field,
            z_start_mm=line_start_z,
            transverse_extent_mm=transverse,
            grid_size=grid_size,
            z_min_mm=sim_z_min,
            z_max_mm=sim_z_max,
            step_mm=line_step,
        )
    potential = active_potential()
    wide_plot(
        trap_scene_figure(
            configuration,
            field,
            potential,
            field_lines=paths,
            histories=[],
            show_potential_slice=False,
            z_min_mm=sim_z_min,
            z_max_mm=sim_z_max,
        ),
        key="field_3d",
    )

    st.markdown("### Point interpolation — Bx, By, Bz and |B|")
    if hasattr(field, "x_m") and hasattr(field, "y_m"):
        x_min = float(np.min(field.x_m) * 1e3)
        x_max = float(np.max(field.x_m) * 1e3)
        y_min = float(np.min(field.y_m) * 1e3)
        y_max = float(np.max(field.y_m) * 1e3)
    else:
        x_min = y_min = -float(definition.inner_radius_mm * 0.95)
        x_max = y_max = float(definition.inner_radius_mm * 0.95)
    q1, q2, q3 = st.columns(3)
    qx = float(
        q1.number_input(
            "Probe x (mm)",
            min_value=x_min,
            max_value=x_max,
            value=float(np.clip(0.0, x_min, x_max)),
            step=0.5,
            key="field_probe_x",
        )
    )
    qy = float(
        q2.number_input(
            "Probe y (mm)",
            min_value=y_min,
            max_value=y_max,
            value=float(np.clip(0.0, y_min, y_max)),
            step=0.5,
            key="field_probe_y",
        )
    )
    qz = float(
        q3.number_input(
            "Probe z (mm)",
            min_value=float(sim_z_min),
            max_value=float(sim_z_max),
            value=float(0.5 * (sim_z_min + sim_z_max)),
            step=1.0,
            key="field_probe_z",
        )
    )
    try:
        vector = np.asarray(field.vector_t(np.array([qx, qy, qz], dtype=float)), dtype=float)
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Bx", f"{vector[0]:.8f} T")
        m2.metric("By", f"{vector[1]:.8f} T")
        m3.metric("Bz", f"{vector[2]:.8f} T")
        m4.metric("|B|", f"{np.linalg.norm(vector):.8f} T")
    except Exception as exc:
        st.warning(f"Field probe is outside the current dataset/domain: {exc}")

    if case.field_mode is FieldMode.CALCULATED:
        with st.expander("Calculated-field source table — all imported rows", expanded=False):
            rows = calculated_field_rows_for_display()
            field_frame = pd.DataFrame(
                rows, columns=["x_m", "y_m", "z_m", "Bx_T", "By_T", "Bz_T", "B_T"]
            )
            st.caption(
                f"{len(field_frame):,} imported points with explicit SI units and a complete export path."
            )
            wide_df(field_frame, height=420)
            st.download_button(
                "Download complete B-field table CSV",
                field_frame.to_csv(index=False),
                file_name="calculated_bfield_rows.csv",
                mime="text/csv",
            )

    if calculated_field_source.startswith("Private") and private_available:
        st.markdown("### Input grid audit")
        audit = audit_bfield_directory(PRIVATE_BFIELD)
        wide_df(pd.DataFrame([audit.as_dict()]))


def _roi_editor(image: np.ndarray) -> list[tuple[int, int, int, int]]:
    base = current_rois(image.shape)
    roi_frame = pd.DataFrame(base, columns=["x0_px", "x1_px", "y0_px", "y1_px"])
    roi_frame.insert(0, "region", [f"BG {index + 1}" for index in range(len(roi_frame))])
    revision = int(_ss().get("beam_roi_editor_revision", 0) or 0)
    edited = wide_data_editor(
        roi_frame,
        num_rows="dynamic",
        hide_index=True,
        key=f"beam_roi_editor_{revision}",
        disabled=["region"],
    )
    rectangles: list[tuple[int, int, int, int]] = []
    for row in edited.itertuples(index=False):
        coordinates = row[1:]
        if any(pd.isna(v) for v in coordinates):
            continue
        rectangle = tuple(int(v) for v in coordinates)  # type: ignore[arg-type]
        x0, x1, y0, y1 = rectangle
        h, w = image.shape
        if not (0 <= x0 < x1 <= w and 0 <= y0 < y1 <= h):
            raise ValueError(f"ROI {rectangle} lies outside the {w}×{h} beam image")
        rectangles.append(rectangle)
    if not rectangles:
        raise ValueError(
            "At least one non-empty background ROI is required for background subtraction"
        )
    _ss()["beam_roi_rectangles"] = rectangles
    _ss()["beam_roi_shape"] = tuple(image.shape)
    return rectangles


def render_beam() -> None:
    st.subheader("Neutron-beam image laboratory")
    if beam_crop_mode.startswith("Draw rectangle"):
        st.markdown("### Select the image region to analyze")
        full_image, full_name, source_metadata = load_beam_source_array()
        st.caption(
            f"Source: {full_name} · selected image {int(source_metadata.get('frame_index', 0)) + 1} "
            f"of {int(source_metadata.get('frame_count', 1))} · drag a rectangular box with the mouse."
        )
        selected_crop = selectable_image_plot(
            full_image,
            key="interactive_beam_crop_selector",
            title="Draw the beam-analysis crop",
        )
        if selected_crop:
            _ss()["beam_selected_crop_box"] = selected_crop[-1]
        pending_crop = _ss().get("beam_selected_crop_box")
        if pending_crop is not None:
            st.code(f"x0,x1,y0,y1 = {','.join(str(value) for value in pending_crop)}")
        if st.button(
            "Use selected box as crop",
            key="apply_interactive_beam_crop",
            disabled=pending_crop is None,
            type="primary",
        ):
            _ss()["beam_interactive_crop"] = tuple(int(value) for value in pending_crop)
            _ss().pop("beam_roi_rectangles", None)
            _ss().pop("beam_roi_shape", None)
            rerun_app()
        if not _supports(st.plotly_chart, "on_select"):
            st.info(
                "This Streamlit version does not return mouse selections. Use Manual pixel "
                "rectangle in the sidebar or update the project environment."
            )
    raw, name, crop = load_beam_image()
    transformed = transform_intensity(raw, intensity_transform)
    st.caption(
        f"Source: {name} · analyzed array {raw.shape[1]} × {raw.shape[0]} px · calibration {pixel_size_mm:g} mm/px · crop: {crop['mode']}"
    )
    with st.expander("Show crop provenance", expanded=False):
        st.json(crop)

    if background_mode.startswith("ROI"):
        st.markdown("### 1 · Select background regions")
        st.caption(
            "Drag over background pixels, then add the selection. Repeat to create BG 1, BG 2, …; "
            "on supported browsers, hold Shift while drawing to select several boxes at once. "
            "Saved regions remain overlaid and their exact coordinates stay editable below."
        )
        saved_backgrounds = current_rois(transformed.shape)
        selection_revision = int(_ss().get("beam_selection_revision", 0) or 0)
        selected_background = selectable_image_plot(
            transformed,
            key=f"interactive_background_selector_{selection_revision}",
            title="Select one or more background regions",
            saved_rectangles=saved_backgrounds,
        )
        if selected_background:
            _ss()["beam_selected_background_boxes"] = selected_background
            _ss()["beam_selected_background_box"] = selected_background[-1]
        pending_backgrounds = _ss().get("beam_selected_background_boxes") or []
        if pending_backgrounds:
            pending_frame = pd.DataFrame(
                pending_backgrounds, columns=["x0_px", "x1_px", "y0_px", "y1_px"]
            )
            pending_frame.insert(
                0, "selection", [f"selected {index + 1}" for index in range(len(pending_frame))]
            )
            wide_df(pending_frame)
        add_col, replace_col, undo_col, reset_col = st.columns(4)
        with add_col:
            if st.button(
                "Add selected region(s)",
                key="add_background_box",
                disabled=not pending_backgrounds,
                type="primary",
            ):
                rectangles = current_rois(transformed.shape)
                for pending in pending_backgrounds:
                    candidate = tuple(int(value) for value in pending)
                    if candidate not in rectangles:
                        rectangles.append(candidate)
                _set_beam_rois(rectangles, transformed.shape)
                rerun_app()
        with replace_col:
            if st.button(
                "Replace with selection",
                key="replace_background_boxes",
                disabled=not pending_backgrounds,
            ):
                _set_beam_rois(
                    [tuple(int(value) for value in item) for item in pending_backgrounds],
                    transformed.shape,
                )
                rerun_app()
        with undo_col:
            if st.button(
                "Remove last region",
                key="undo_background_box",
                disabled=len(saved_backgrounds) <= 1,
            ):
                _set_beam_rois(saved_backgrounds[:-1], transformed.shape)
                rerun_app()
        with reset_col:
            if st.button("Restore corner regions", key="reset_background_boxes"):
                _set_beam_rois(default_rois(transformed.shape), transformed.shape)
                rerun_app()
        rectangles = _roi_editor(transformed)
        wide_plot(beam_roi_figure(transformed, pixel_size_mm, rectangles), key="beam_rois")
        if background_mode.startswith("ROI planar"):
            corrected, fitted, coefficients = remove_planar_background(
                transformed, rectangles, clip_negative=False
            )
            c1, c2, c3 = st.columns(3)
            c1.metric("Plane offset c₀", f"{coefficients[0]:.6g}")
            c2.metric("Plane x slope", f"{coefficients[1]:.6g} / px")
            c3.metric("Plane y slope", f"{coefficients[2]:.6g} / px")
            st.caption(
                "An order-1 polynomial surface is fitted only to the selected background regions; the ROI coordinates and fitted coefficients are retained for reproducibility."
            )
        else:
            level = roi_background(transformed, rectangles, statistic=background_mode.split()[1])
            corrected = transformed - level
            fitted = None
            st.metric(background_mode, f"{level:.6g}")
    elif background_mode == "Border median":
        rectangles = []
        level = estimate_background(transformed)
        corrected = transformed - level
        fitted = None
        st.metric("Border-median background", f"{level:.6g}")
    elif background_mode == "Manual constant":
        rectangles = []
        corrected = transformed - manual_background
        fitted = None
        st.metric("Manual background", f"{manual_background:.6g}")
    else:
        rectangles = []
        corrected = transformed.copy()
        fitted = None

    st.markdown("### 2 · Inspect before and after background removal")
    c1, c2 = st.columns(2)
    with c1:
        wide_plot(beam_image_figure(transformed, pixel_size_mm), key="beam_raw")
    with c2:
        corrected_fig = beam_image_figure(corrected, pixel_size_mm)
        corrected_fig.update_layout(title="Background-corrected beam image")
        wide_plot(corrected_fig, key="beam_corrected")
    if fitted is not None:
        with st.expander("Show fitted background plane"):
            fit_fig = beam_image_figure(fitted, pixel_size_mm)
            fit_fig.update_layout(title="Fitted order-1 background surface")
            wide_plot(fit_fig, key="beam_background_plane")

    st.markdown("### 3 · Calculate circular / radial distribution")
    profile = radial_profile(
        corrected,
        pixel_size_mm=pixel_size_mm,
        background=0.0,
        centroid_method="gaussian",
        probability_convention=probability_convention,
        source=name,
        clip_negative=False,
    )
    entire = profile
    profile = restrict_profile(profile, radius_limit)
    st.info(
        (
            "Annular area weighting"
            if probability_convention == "area_weighted"
            else "Circular mean intensity"
        )
        + f" with a Gaussian center. The radius limit removes {profile.excluded_probability:.5%} of the original probability."
    )
    wide_plot(radial_profile_figure(profile), key="beam_radial_profile")
    if profile.excluded_probability:
        with st.expander("Inspect the full profile and the excluded tail"):
            original_plot = radial_profile_figure(entire)
            original_plot.add_vline(x=radius_limit, line_dash="dash", line_color="#ac521c")
            wide_plot(original_plot, key="unrestricted_profile")
            st.download_button(
                "Full profile CSV",
                pd.DataFrame(
                    {
                        "radius_mm": entire.radius_mm,
                        "mean": entire.intensity,
                        "weight": entire.radial_pdf,
                    }
                ).to_csv(index=False),
                "full_profile.csv",
                "text/csv",
            )
    cx, cy = profile.centroid_x_px, profile.centroid_y_px
    c1, c2, c3 = st.columns(3)
    c1.metric("Beam center x", f"{cx:.3f} px")
    c2.metric("Beam center y", f"{cy:.3f} px")
    try:
        dh, dv, dm = threshold_diameter_mm(
            corrected, pixel_size_mm=pixel_size_mm, centroid=(cx, cy), background=0.0
        )
        from bl2_trap.beam import _threshold_crossing_width

        projections = [corrected.sum(axis=i) for i in (0, 1)]
        widths = [_threshold_crossing_width(a, pixel_size_mm, 0.05) for a in projections]
        c3.metric("Mean 5% projection width", f"{np.mean(widths):.3f} mm")
        st.caption(
            f"Summing over rows gives {widths[0]:.3f} mm horizontally. Summing over columns gives {widths[1]:.3f} mm vertically. The two center cuts give {dh:.3f} and {dv:.3f} mm. These measurements leave your angle unchanged."
        )
        with st.expander("Inspect the 5% crossings"):
            fig = go.Figure()
            for y, title, center in zip(
                projections, ["Horizontal", "Vertical"], [cx, cy], strict=True
            ):
                fig.add_scatter(
                    x=(np.arange(len(y)) - center) * pixel_size_mm,
                    y=y / y.max(),
                    name=title,
                    mode="lines",
                )
            fig.add_hline(y=0.05, line_dash="dash", line_color="#ac521c")
            fig.update_layout(
                xaxis_title="Distance from fitted center (mm)",
                yaxis_title="Projection / maximum",
                height=350,
            )
            wide_plot(fig, key="beam_widths")
    except Exception as exc:
        c3.warning(f"Diameter estimate unavailable: {exc}")

    with st.expander("Fit the generalized radial model", expanded=False):
        st.caption(
            "Fit a·exp[-rᵇ/(2c²)] as a diagnostic summary. The fit does not replace the measured radial profile used by the Monte Carlo."
        )
        try:
            parameters, fitted_values = fit_generalized_radial_profile(profile)
            fit_figure = go.Figure()
            fit_figure.add_trace(
                go.Scatter(
                    x=profile.radius_mm, y=profile.intensity, mode="lines", name="Radial intensity"
                )
            )
            fit_figure.add_trace(
                go.Scatter(
                    x=profile.radius_mm, y=fitted_values, mode="lines", name="a·exp[-rᵇ/(2c²)] fit"
                )
            )
            fit_figure.update_layout(
                title="Generalized radial-profile fit",
                xaxis_title="Radius (mm)",
                yaxis_title="Relative intensity",
            )
            wide_plot(fit_figure, key="beam_generalized_fit")
            f1, f2, f3 = st.columns(3)
            f1.metric("a", f"{parameters[0]:.6g}")
            f2.metric("b", f"{parameters[1]:.6g}")
            f3.metric("c", f"{parameters[2]:.6g} mm")
        except Exception as exc:
            st.warning(
                f"Generalized radial fit could not be evaluated for the current profile: {exc}"
            )

    st.markdown("### 3b · Save the beam-model products")
    roi_payload = json.dumps(
        {"image": name, "crop": crop, "rois_px": rectangles, "pixel_size_mm": pixel_size_mm},
        indent=2,
    )
    st.download_button(
        "Download ROI/crop JSON",
        roi_payload,
        file_name="beam_rois.json",
        mime="application/json",
    )
    radial_frame = pd.DataFrame(
        {"radius_mm": profile.radius_mm, "intensity": profile.intensity, "pdf": profile.radial_pdf}
    )
    st.download_button(
        "Download radial profile CSV",
        radial_frame.to_csv(index=False),
        file_name="beam_radial_profile.csv",
        mime="text/csv",
    )
    buffer = io.BytesIO()
    np.save(buffer, corrected)
    st.download_button(
        "Download corrected beam array (.npy)",
        buffer.getvalue(),
        file_name="beam_background_corrected.npy",
        mime="application/octet-stream",
    )

    st.markdown("### 4 · Divergence calculator")
    st.write(
        {
            "upstream radius r1 (mm)": divergence_upstream_radius,
            "downstream radius r2 (mm)": divergence_downstream_radius,
            "separation L (mm)": divergence_baseline,
            "input angle (rad)": divergence_value,
            "applied angle (rad)": divergence_value if current_case().divergent_beam else 0.0,
            "small-angle Δr/L (rad)": approximate_angle,
            "arctangent angle (rad)": geometric_angle,
        }
    )


def render_recoil() -> None:
    st.subheader("Neutron-decay proton recoil spectrum")
    scientific = build_dissertation_recoil_spectrum(50_001)
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=scientific.energy_ev,
            y=scientific.pdf_per_ev,
            mode="lines",
            name="Nachtmann recoil spectrum",
        )
    )
    fig.update_layout(
        title="Nachtmann recoil-energy probability density",
        xaxis_title="Proton kinetic energy T (eV)",
        yaxis_title="Probability density (1/eV)",
        hovermode="x unified",
    )
    wide_plot(fig, key="recoil_compare")
    mean = float(trapezoid(scientific.energy_ev * scientific.pdf_per_ev, scientific.energy_ev))
    c1, c2, c3 = st.columns(3)
    c1.metric("Physical endpoint", f"{scientific.endpoint_ev:.3f} eV")
    c2.metric("Peak energy", f"{scientific.peak_energy_ev:.2f} eV")
    c3.metric("Mean energy", f"{mean:.2f} eV")
    st.caption(
        "Production events are drawn from the Nachtmann curve with vectorized von Neumann "
        "acceptance–rejection and converted to isotropic nonrelativistic velocities."
    )


def _validate_run_requirements(case: MonteCarloCase) -> None:
    if geometry_error:
        raise ValueError(geometry_error)
    try:
        validate_case_configuration(configuration, case)
    except ValueError as exc:
        raise ValueError(
            "This recipe requires complete measured geometry. Enable individual "
            "lengths and provide one electrode length and one gap separation for "
            "every physical element."
        ) from exc


def _compact_duration(seconds: float) -> str:
    """Format long Monte Carlo elapsed/ETA values without oversized decimals."""
    if not np.isfinite(seconds) or seconds < 0:
        return "estimating"
    total = int(round(seconds))
    days, remainder = divmod(total, 86400)
    hours, remainder = divmod(remainder, 3600)
    minutes, secs = divmod(remainder, 60)
    if days:
        return f"{days}d {hours:02d}h {minutes:02d}m"
    if hours:
        return f"{hours}h {minutes:02d}m"
    if minutes:
        return f"{minutes}m {secs:02d}s"
    return f"{secs}s"


def render_simulation() -> None:
    st.subheader("Monte Carlo")
    case = current_case()
    _validate_run_requirements(case)
    run_configuration = configuration_for_case(configuration, case)
    engine_label = "Equal-time guiding-center RK4"
    sampler_label = "Nachtmann/von Neumann recoil and isotropic sampler"
    st.markdown(
        f'<div class="card"><span class="step">Active scenario</span><h3>{case.description}</h3><div class="small">Field: {case.field_mode.value} · beam: {case.beam_mode.value} · divergent: {case.divergent_beam} · lengths: {case.length_mode.value} · engine: {engine_label} · event sampler: {sampler_label}</div></div>',
        unsafe_allow_html=True,
    )

    st.info(
        "The vectorized runner "
        "evaluates many independent protons together without changing the RK4 time step or physics."
    )

    field = active_field(case)
    potential = active_potential(run_configuration)
    profile, _, _, _, beam_analysis = active_beam_profile(case)
    run_settings = settings_for()
    context = SimulationContext(
        field=field,
        potential=potential,
        beam_profile=profile,
        recoil_spectrum=_chapter5_recoil_spectrum_cached(),
    )

    if profile is not None:
        if profile.excluded_probability:
            st.warning(
                f"The upstream limit excludes {profile.excluded_probability:.5%} of radial probability. The result applies to this restricted source."
            )
        if isinstance(field, MagneticField):
            with st.expander("Check beam coverage"):
                st.write(
                    "Compare the selected beam with the full corrected profile on the same grid. Each sample keeps every draw. A guard flag marks the extra one-cell start margin. Only the grid checks count actual exits."
                )
                sample_size = int(
                    st.number_input(
                        "Coverage check vertices",
                        min_value=100,
                        max_value=100000,
                        value=5000,
                        step=100,
                    )
                )
                tag = (scientific_input_fingerprint(), sample_size)
                if st.button("Check field coverage"):
                    from bl2_trap.simulation import field_coverage

                    sources = [("Selected", profile, radius_limit)]
                    if radius_limit:
                        full, *_ = active_beam_profile(case, full=True)
                        sources.append(("Full", full, 0.0))
                    results = []
                    failed = []
                    with st.spinner("Following each draw on the supplied grid"):
                        for title, model, limit in sources:
                            bad = []
                            stats = field_coverage(
                                case,
                                replace(context, beam_profile=model),
                                replace(run_settings, n_vertices=sample_size),
                                well_geometry(run_configuration),
                                failures=bad,
                            )
                            results.append(dict(source=title, radius_limit_mm=limit, **stats))
                            failed.extend(dict(source=title, **row) for row in bad)
                    _ss()["beam_check"] = (
                        tag,
                        dict(
                            results=results,
                            failures=failed,
                            input_fingerprint=tag[0],
                            beam_sha256=selected_beam_sha256(),
                            field_sha256=selected_field_sha256(),
                        ),
                    )
                saved = _ss().get("beam_check")
                if saved and saved[0] == tag:
                    report = saved[1]
                    rows = pd.DataFrame(report["results"]).set_index("source")
                    first = rows.iloc[0]
                    if first.invalid or first.last_outside_grid:
                        st.error(
                            f"Selected source has {int(first.invalid):,} unresolved draws. Inspect the failed events below."
                        )
                    elif first.guard_flags:
                        st.warning(
                            "All draws resolved, but some starts lie within one cell of the edge. Strict runs require that extra margin."
                        )
                    else:
                        st.success(
                            f"All {int(first.vertices):,} selected draws stayed inside the grid through classification."
                        )
                    st.dataframe(
                        rows[
                            [
                                "vertices",
                                "births_outside_grid",
                                "centers_outside_grid",
                                "rk_outside_grid",
                                "last_outside_grid",
                                "missing_last",
                                "other_invalid",
                                "guard_flags",
                            ]
                        ].T,
                        width="stretch",
                    )
                    st.caption(
                        "Largest absolute x or y in mm. A failed trial step counts toward the RK maximum. The last point is the last accepted guiding center."
                    )
                    st.dataframe(
                        rows[
                            [
                                "max_birth_xy_mm",
                                "max_center_xy_mm",
                                "max_rk_xy_mm",
                                "max_last_xy_mm",
                            ]
                        ].T,
                        width="stretch",
                    )
                    if report["failures"]:
                        st.caption(
                            "Failure stage 1 is birth, 2 is the initial center, 3 to 5 are intermediate field queries, 6 is the trial endpoint and 0 denotes another error."
                        )
                        st.dataframe(pd.DataFrame(report["failures"]), hide_index=True)
                    st.download_button(
                        "Save coverage check",
                        json.dumps(report, indent=2, allow_nan=False),
                        "coverage.json",
                        "application/json",
                    )

    prod_col, run_col = st.columns([1.25, 0.75])
    with prod_col:
        production = st.checkbox(
            "Fixed trapped-proton target",
            key="production_stopping_rule",
        )
        target_trapped = int(
            st.number_input(
                "Target trapped protons",
                min_value=1,
                step=1000,
                disabled=not production,
                key="target_trapped",
            )
        )
    with run_col:
        requested_fingerprint = run_fingerprint(
            production=production, target_trapped=target_trapped
        )
        simulation_cache = _ss().get("simulation_result_cache")
        if not isinstance(simulation_cache, dict):
            simulation_cache = {}
            _ss()["simulation_result_cache"] = simulation_cache
        cached_candidate = simulation_cache.get(requested_fingerprint)
        cached_has_events = isinstance(cached_candidate, DetailedSimulationResult) and len(
            cached_candidate.events
        ) >= min(n_vertices, cached_candidate.summary.vertices)
        cached_archive_valid = (
            isinstance(cached_candidate, DetailedSimulationResult)
            and cached_candidate.event_archive_path is not None
            and Path(cached_candidate.event_archive_path).is_file()
            and cached_candidate.event_archive_rows == cached_candidate.summary.vertices
        )
        cached_available = isinstance(cached_candidate, DetailedSimulationResult) and (
            not production
            or (cached_has_events and (not write_complete_event_archive or cached_archive_valid))
        )
        force_recompute = st.checkbox(
            "Force recomputation",
            value=False,
            help=(
                "Normally an identical setup and seed reuse the completed in-session result. "
                "Enable this only for a deliberate repeat calculation."
            ),
        )
        run_label = (
            "Load cached result"
            if cached_available and not force_recompute and not draw_seed
            else "Run simulation"
        )
        run = st.button(run_label, type="primary", on_click=choose_run_seed)
        if cached_available and not force_recompute and not draw_seed:
            st.caption("A completed result with the same scientific inputs and seed is cached.")

    if production and target_trapped >= 1_000_000:
        st.warning(
            "This is a large production job. Tens or hundreds of millions of trapped "
            "protons require hundreds of millions of RK4 trajectories and can take hours on a "
            "laptop. Progress, throughput, elapsed time, and ETA now update after every vector "
            "batch. Keep the application and computer awake until completion."
        )
    if production and write_complete_event_archive:
        estimated_vertices = int(np.ceil(target_trapped / 0.34))
        estimated_gib = estimated_vertices * 220.0 / (1024.0**3)
        st.caption(
            "Complete event export is enabled. A rough compressed-size estimate at a 34% "
            f"trapped fraction is {estimated_gib:.2f} GiB for about {estimated_vertices:,} rows; "
            "actual size depends on trajectories and text compression. Export is streamed and "
            "does not duplicate those rows in memory."
        )

    if run:
        if cached_available and not force_recompute and not draw_seed:
            detailed = cached_candidate
            _ss()["last_detailed"] = detailed
            _ss()["last_run_configuration"] = run_configuration
            _ss()["last_run_case"] = case
            _ss()["last_run_profile"] = profile
            _ss()["last_run_settings"] = run_settings
            st.success(
                "Identical completed result loaded from the session cache; field, potential, "
                "source sampling, and RK4 transport were not recalculated."
            )
        else:
            progress = st.progress(0.0)
            status_box = st.empty()
            start = time.perf_counter()
            status_box.info(
                f"Preparing the first {production_batch_size:,}-vertex RK4 batch…"
                if production
                else "Preparing sampled decay vertices…"
            )
            retained_frames: list[pd.DataFrame] = []
            retained_count = 0
            event_writer: EventArchiveWriter | None = None
            if production and write_complete_event_archive:
                if "session_archives" not in _ss():
                    _ss()["session_archives"] = tempfile.TemporaryDirectory(prefix="trap-events-")
                event_writer = EventArchiveWriter(
                    Path(_ss()["session_archives"].name),
                    requested_fingerprint,
                    compression_level=1,
                )
            energy_histogram_edges = np.linspace(
                0.0, _chapter5_recoil_spectrum_cached().endpoint_ev, 81
            )
            energy_histogram_counts = np.zeros(80, dtype=np.int64)
            radius_histogram_max = run_configuration.definition.inner_radius_mm
            if isinstance(profile, BeamProfile) and profile.radius_mm.size:
                profile_max = float(np.max(profile.radius_mm))
                if case.divergent_beam:
                    endpoint_scales = np.array(
                        [run_settings.z_min_mm, run_settings.z_max_mm], dtype=float
                    )
                    endpoint_scales = (
                        1.0
                        + (run_settings.reference_z_upstream_mm - endpoint_scales)
                        * np.tan(run_settings.divergence_angle_rad)
                        / run_settings.upstream_radius_mm
                    )
                    profile_max *= float(np.max(endpoint_scales))
                radius_histogram_max = max(radius_histogram_max, profile_max * 1.02)
            radius_histogram_edges = np.linspace(0.0, radius_histogram_max, 71)
            radius_histogram_counts = np.zeros(70, dtype=np.int64)

            def update(done: int, total: int) -> None:
                fraction = min(1.0, done / max(total, 1))
                progress.progress(fraction)
                elapsed_now = max(time.perf_counter() - start, 1e-9)
                if done > 0:
                    rate = done / elapsed_now
                    remaining = max(total - done, 0)
                    eta = remaining / rate if rate > 0 else np.nan
                    status_box.info(
                        f"RK4 production running: {done:,} / {total:,} trapped "
                        f"({100.0 * fraction:.4f}%) · {rate:,.0f} trapped/s · "
                        f"elapsed {_compact_duration(elapsed_now)} · ETA {_compact_duration(eta)}"
                    )
                else:
                    status_box.info(
                        "RK4 production started; progress will update after the first vector batch."
                    )

            def retain_source_events(
                positions: np.ndarray,
                velocities: np.ndarray,
                energies: np.ndarray,
                batch: Any,
            ) -> None:
                nonlocal retained_count
                energy_histogram_counts[:] += np.histogram(energies, bins=energy_histogram_edges)[0]
                radius_histogram_counts[:] += np.histogram(
                    np.hypot(positions[:, 0], positions[:, 1]),
                    bins=radius_histogram_edges,
                )[0]
                archive_start = event_writer.rows + 1 if event_writer is not None else 1
                if event_writer is not None:
                    batch_frame = event_frame_from_source_batch(
                        positions,
                        velocities,
                        energies,
                        batch,
                        proton_id_start=archive_start,
                    )
                    event_writer.write(batch_frame)
                else:
                    batch_frame = None
                remaining = max(0, n_vertices - retained_count)
                take = min(remaining, positions.shape[0])
                if take:
                    if batch_frame is None:
                        sample_frame = event_frame_from_source_batch(
                            positions[:take],
                            velocities[:take],
                            energies[:take],
                            batch,
                            proton_id_start=retained_count + 1,
                        )
                    else:
                        sample_frame = batch_frame.iloc[:take].copy()
                    retained_frames.append(sample_frame)
                    retained_count += take

            try:
                if production:
                    summary = run_until_trapped(
                        run_configuration,
                        case_id,
                        context,
                        target_trapped,
                        run_settings,
                        batch_size=production_batch_size,
                        progress=update,
                        batch_observer=retain_source_events,
                        case_override=case,
                    )
                    events = (
                        pd.concat(retained_frames, ignore_index=True)
                        if retained_frames
                        else pd.DataFrame()
                    )
                    summary.metadata["retained_event_records"] = len(events)
                    archive_rows = event_writer.rows if event_writer is not None else 0
                    if event_writer is not None and archive_rows != summary.vertices:
                        raise RuntimeError(
                            f"complete event archive has {archive_rows:,} rows but the run "
                            f"processed {summary.vertices:,} decay vertices"
                        )
                    archive_path = event_writer.finalize() if event_writer is not None else None
                    detailed = DetailedSimulationResult(
                        summary=summary,
                        events=events,
                        event_archive_path=str(archive_path) if archive_path is not None else None,
                        event_archive_rows=archive_rows,
                    )
                else:
                    detailed = run_detailed_simulation(
                        run_configuration,
                        case_id,
                        context,
                        run_settings,
                        case_override=case,
                        progress=update,
                    )
                    energy_histogram_counts[:] = np.histogram(
                        detailed.events["kinetic_energy_ev"], bins=energy_histogram_edges
                    )[0]
                    radius_histogram_counts[:] = np.histogram(
                        detailed.events["r_birth_mm"], bins=radius_histogram_edges
                    )[0]
                detailed.summary.metadata["source_diagnostic_histograms"] = {
                    "vertices": int(energy_histogram_counts.sum()),
                    "energy_edges_ev": energy_histogram_edges.tolist(),
                    "energy_counts": energy_histogram_counts.tolist(),
                    "radius_edges_mm": radius_histogram_edges.tolist(),
                    "radius_counts": radius_histogram_counts.tolist(),
                }
                detailed.summary.metadata["elapsed_seconds"] = time.perf_counter() - start
                detailed.summary.metadata["run_fingerprint"] = requested_fingerprint
                detailed.summary.metadata["field_sha256"] = selected_field_sha256()
                detailed.summary.metadata.update(
                    radius_limit_mm=radius_limit if profile else 0.0,
                    excluded_probability=profile.excluded_probability if profile else 0.0,
                    applied_angle_rad=divergence_value if case.divergent_beam else 0.0,
                    reference_z_upstream_mm=beam_plane,
                )
                detailed.summary.metadata["beam_sha256"] = selected_beam_sha256()
                detailed.summary.metadata["beam_input_name"] = (
                    "line beam"
                    if case.beam_mode is BeamMode.LINE
                    else uploaded_beam.name
                    if uploaded_beam is not None
                    else "beam.npy"
                    if beam_source_label.startswith("Private")
                    else "synthetic_beam.npy"
                    if beam_source_label.startswith("Synthetic")
                    else "line beam"
                )
                detailed.summary.metadata["field_mode_used"] = case.field_mode.value
                detailed.summary.metadata["beam_mode_used"] = case.beam_mode.value
                detailed.summary.metadata["field_source_used"] = (
                    f"Uniform axial field ({uniform_field_strength:.9g} T)"
                    if isinstance(field, UniformMagneticField)
                    else calculated_field_source
                )
                detailed.summary.metadata["field_input_names"] = (
                    [f"uniform axial field {uniform_field_strength:.9g} T"]
                    if isinstance(field, UniformMagneticField)
                    else mapped_field_names()
                )
                detailed.summary.metadata["beam_tiff_frame_index"] = (
                    beam_tiff_frame_index
                    if uploaded_beam is not None
                    and Path(uploaded_beam.name).suffix.lower() in {".tif", ".tiff"}
                    else None
                )
                detailed.summary.metadata["beam_pixel_size_source"] = (
                    "TIFF resolution metadata"
                    if uploaded_beam is not None
                    and Path(uploaded_beam.name).suffix.lower() in {".tif", ".tiff"}
                    and bool(_ss().get("use_tiff_pixel_calibration", False))
                    else "user supplied"
                )
                if isinstance(beam_analysis, dict):
                    detailed.summary.metadata["beam_crop"] = beam_analysis.get("crop")
                    detailed.summary.metadata["beam_background"] = beam_analysis.get("background")
                    coefficients = beam_analysis.get("coefficients")
                    detailed.summary.metadata["beam_background_plane_coefficients"] = (
                        np.asarray(coefficients, dtype=float).tolist()
                        if coefficients is not None
                        else None
                    )
                    detailed.summary.metadata["beam_background_rois_px"] = beam_analysis.get(
                        "background_rois_px", []
                    )
                detailed.summary.metadata["production_batch_size"] = production_batch_size
                detailed.summary.metadata["potential_numerics"] = {
                    **potential.metadata,
                    "bertram_series_modes": bertram_series_modes,
                    "bertram_chunk_size": bertram_chunk_size,
                    "radial_step_mm": potential_radius_step,
                    "axial_step_mm": potential_z_step,
                }
                _ss()["last_detailed"] = detailed
                _ss()["last_run_configuration"] = run_configuration
                _ss()["last_run_case"] = case
                _ss()["last_run_profile"] = profile
                _ss()["last_run_settings"] = run_settings
                record_result(
                    detailed,
                    run_configuration,
                    case,
                    potential,
                    beam_analysis,
                    "Sample",
                    target_trapped if production else n_vertices,
                    production,
                    profile,
                )
                if len(simulation_cache) >= 4 and requested_fingerprint not in simulation_cache:
                    simulation_cache.pop(next(iter(simulation_cache)))
                simulation_cache[requested_fingerprint] = detailed
                while len(simulation_cache) > 8:
                    simulation_cache.pop(next(iter(simulation_cache)))
                progress.progress(1.0)
                status_box.success("Simulation completed and cached")
            except Exception as exc:
                if event_writer is not None:
                    event_writer.abort()
                st.warning(f"Run stopped. {exc}")
                return

    detailed = _ss().get("last_detailed")
    if detailed is None:
        st.info(
            "No result is cached yet. Click **Run simulation**. Default public/synthetic settings are designed to work without external files."
        )
        return
    assert isinstance(detailed, DetailedSimulationResult)
    summary = detailed.summary
    result_configuration = _ss().get("last_run_configuration")
    if not isinstance(result_configuration, TrapConfiguration):
        result_configuration = run_configuration
    result_case = _ss().get("last_run_case")
    if not isinstance(result_case, MonteCarloCase):
        result_case = case
    result_profile = _ss().get("last_run_profile")
    result_settings = _ss().get("last_run_settings")
    if not isinstance(result_settings, SimulationSettings):
        result_settings = settings_for()
    current_fingerprint = run_fingerprint(production=production, target_trapped=target_trapped)
    if summary.metadata.get("run_fingerprint") != current_fingerprint:
        st.warning(
            "Controls have changed since this result was calculated. The cached result remains "
            "visible for comparison, but rerun before treating it as the active setup."
        )
    elapsed = float(summary.metadata.get("elapsed_seconds", 0.0))
    untrapped = summary.escaped_upstream + summary.escaped_downstream
    first_row = st.columns(3)
    first_row[0].metric("Decay vertices required", f"{summary.vertices:,}")
    first_row[1].metric("Trapped protons", f"{summary.trapped:,}")
    first_row[2].metric("Untrapped protons", f"{untrapped:,}")
    second_row = st.columns(3)
    second_row[0].metric("Numerical-quality failures", f"{summary.invalid:,}")
    second_row[1].metric("Trapped fraction", f"{summary.trapped_fraction:.6f}")
    second_row[2].metric("Elapsed time", f"{elapsed:.2f} s")
    uncertainty_method = str(summary.metadata.get("uncertainty_method", "statistical"))
    st.caption(
        f"Stopping-rule-aware statistical uncertainty ({uncertainty_method}): "
        f"{summary.statistical_uncertainty:.6f}"
    )
    historical_uncertainty = summary.metadata.get("historical_source_count_uncertainty")
    if historical_uncertainty is not None:
        st.caption(
            "Archived source-count convention √T/N, shown for reference: "
            f"{float(historical_uncertainty):.6f}"
        )
    domain_rejections = int(summary.metadata.get("field_domain_rejected_proposals", 0))
    if domain_rejections:
        st.caption(
            f"Field-domain coverage safeguard: {domain_rejections:,} source proposals outside "
            "the finite calculated-field rectangle were replaced before transport. They are not "
            "counted as decay vertices or proton outcomes; no field extrapolation was used."
        )
    if summary.invalid:
        st.error(
            "One or more trajectories could not be evaluated inside the supplied field or "
            "potential domain. This is a numerical-quality failure, not a third proton outcome; "
            "correct the input domain before using this run for a scientific comparison."
        )

    if (
        REFERENCE_TABLES_AVAILABLE
        and summary.case_id != 99
        and not summary.invalid
        and run_configuration.door_start_electrode == 1
        and simulation_field_choice == SCENARIO_FIELD_OPTION
        and run_configuration.definition in (MARK_II, MARK_III)
        and (case.field_mode == FieldMode.UNIFORM or calculated_field_source.startswith("Private"))
        and (case.beam_mode == BeamMode.LINE or beam_source_label.startswith("Private"))
    ):
        st.caption(
            "Historical comparison by case and length. Check all other settings, including source coverage, before interpreting a difference."
        )
        reference_key = "mark_ii" if summary.trap_kind is TrapKind.MARK_II else "mark_iii"
        reference_rows = load_outcomes(reference_key)
        reference_match = reference_rows.loc[
            (reference_rows["case_id"] == summary.case_id)
            & (reference_rows["central_electrodes"] == summary.central_electrodes)
        ]
        if not reference_match.empty:
            reference_fraction = float(reference_match.iloc[0]["percent_trapped"]) / 100.0
            difference = summary.trapped_fraction - reference_fraction
            r1, r2, r3 = st.columns(3)
            r1.metric("Reference trapped fraction", f"{reference_fraction:.6f}")
            r2.metric("Simulation − reference", f"{difference:+.6f}")
            r3.metric(
                "Difference / simulation σ",
                f"{difference / summary.statistical_uncertainty:+.2f}"
                if summary.statistical_uncertainty > 0
                else "n/a",
            )
            st.caption(
                "The reference value used tens to hundreds of millions of trapped protons. "
                "A small interactive run should agree statistically, not reproduce the last "
                "digits of a different random-number sequence."
            )

    export_a, export_b = st.columns(2)
    with export_a:
        st.download_button(
            "Download this result (JSON)",
            json.dumps(summary.as_dict(), indent=2, default=str),
            file_name="proton_trap_simulation_summary.json",
            mime="application/json",
            key="simulation_summary_download",
        )
    with export_b:
        st.download_button(
            "Download this configuration (JSON)",
            configuration_json(),
            file_name="proton_trap_run_configuration.json",
            mime="application/json",
            key="simulation_configuration_download",
        )
    archive_path = Path(detailed.event_archive_path) if detailed.event_archive_path else None
    if archive_path is not None and archive_path.is_file():
        with archive_path.open("rb") as archive_handle:
            st.download_button(
                f"Download complete event table — {detailed.event_archive_rows:,} rows (.csv.gz)",
                archive_handle,
                file_name=archive_path.name,
                mime="application/gzip",
                key="simulation_complete_event_archive_download",
            )
        st.caption(
            "The compressed table contains one row for every produced decay vertex, including "
            "birth position, sampled energy and velocity, initial guiding center, outcome, "
            "reflection flags, minimum parallel energy, RK4 steps, and numerical message."
        )
    elif summary.metadata.get("stopping_rule") == "fixed_trapped_count":
        st.warning(
            "This production result has no complete event archive because complete export was "
            "disabled for that run. Rerun with 'Save every production event' enabled to create it."
        )

    if detailed.events.empty:
        st.info("This result contains summary counts only; no event reservoir was retained.")
        st.json(summary.as_dict(), expanded=False)
        st.markdown("### Saved configuration results")
        render_saved_results(key_prefix="simulation")
        return

    events = detailed.events
    source_histograms = summary.metadata.get("source_diagnostic_histograms", {})
    if not isinstance(source_histograms, dict):
        source_histograms = {}
    st.markdown("### Event diagnostics")
    retained = int(summary.metadata.get("retained_event_records", len(events)))
    if summary.metadata.get("stopping_rule") == "fixed_trapped_count":
        archive_note = (
            f"the complete downloadable archive contains {detailed.event_archive_rows:,} rows."
            if detailed.event_archive_rows
            else "complete event export was disabled for this run."
        )
        st.caption(
            f"The interactive plots use {retained:,} actual events from the same production "
            "run. Aggregate counts and source histograms use all "
            f"{summary.vertices:,} decay vertices; {archive_note}"
        )
    a, b = st.columns(2)
    with a:
        wide_plot(
            event_energy_histogram(
                events,
                spectrum=_chapter5_recoil_spectrum_cached(),
                observed_edges_ev=np.asarray(source_histograms.get("energy_edges_ev"), dtype=float)
                if source_histograms.get("energy_edges_ev") is not None
                else None,
                observed_counts=np.asarray(source_histograms.get("energy_counts"), dtype=float)
                if source_histograms.get("energy_counts") is not None
                else None,
            ),
            key="sim_energy",
        )
    with b:
        wide_plot(
            event_radius_histogram(
                events,
                profile=result_profile if isinstance(result_profile, BeamProfile) else None,
                divergent=result_case.divergent_beam,
                upstream_radius_mm=result_settings.upstream_radius_mm,
                divergence_angle_rad=result_settings.divergence_angle_rad,
                upstream_z_mm=result_settings.reference_z_upstream_mm,
                z_min_mm=result_settings.z_min_mm,
                z_max_mm=result_settings.z_max_mm,
                observed_edges_mm=np.asarray(source_histograms.get("radius_edges_mm"), dtype=float)
                if source_histograms.get("radius_edges_mm") is not None
                else None,
                observed_counts=np.asarray(source_histograms.get("radius_counts"), dtype=float)
                if source_histograms.get("radius_counts") is not None
                else None,
            ),
            key="sim_radius",
        )
    a, b = st.columns(2)
    with a:
        wide_plot(
            event_rz_figure(events, result_configuration, status="trapped"),
            key="sim_trapped_rz",
        )
    with b:
        untrapped_events = events.loc[events["status"].str.startswith("escaped")].copy()
        wide_plot(
            event_rz_figure(untrapped_events, result_configuration),
            key="sim_untrapped_rz",
        )
    a, b = st.columns(2)
    with a:
        wide_plot(event_xy_figure(events), key="sim_xy")
    with b:
        wide_plot(event_xyz_figure(events), key="sim_xyz")
    with st.expander("2-D x-y density and marginal histograms", expanded=False):
        wide_plot(
            event_xy_density_figure(events),
            key="sim_xy_density",
            preserve_ranges=True,
        )

    st.markdown("### Event table")
    if summary.metadata.get("stopping_rule") == "fixed_trapped_count":
        st.caption(
            "The on-screen table is the bounded plotting sample for responsive browsing. "
            "Use the complete compressed event-table download above for every simulated proton."
        )
    wide_df(events, height=360)
    st.download_button(
        "Download on-screen event table CSV"
        if summary.metadata.get("stopping_rule") == "fixed_trapped_count"
        else "Download complete event records CSV",
        events.to_csv(index=False),
        file_name="proton_trap_simulation_events.csv",
        mime="text/csv",
    )
    st.markdown("### Saved configuration results")
    render_saved_results(key_prefix="simulation")


def render_digital_twin() -> None:
    st.subheader("3-D trap scene: watch proton guiding centers move through the trap")
    st.caption(
        "The scene combines the segmented electrode geometry, an optional electrostatic-potential slice, calculated magnetic field lines, and selected proton guiding-center histories. Rotate, zoom, hover, and animate the trajectory."
    )
    case = current_case()
    _validate_run_requirements(case)
    run_configuration = configuration_for_case(configuration, case)
    field = active_field(case)
    potential = active_potential(run_configuration)

    c1, c2, c3, c4, c5, c6 = st.columns(6)
    line_grid = int(c1.slider("B-line grid", 1, 9, 5, 2))
    line_extent_limit = max(0.05, definition.inner_radius_mm * 0.95)
    line_extent = float(
        c2.number_input(
            "B-line extent (mm)",
            min_value=0.01,
            max_value=float(line_extent_limit),
            value=float(min(5.0, line_extent_limit)),
            step=float(min(0.5, max(0.01, line_extent_limit / 10.0))),
            key="digital_bline_extent",
        )
    )
    line_step = float(c3.select_slider("B-line Δz (mm)", [2.0, 1.0, 0.5, 0.25], value=1.0))
    line_start_z = float(
        c4.number_input(
            "B-line start z (mm)",
            min_value=float(sim_z_min),
            max_value=float(sim_z_max),
            value=float(0.5 * (sim_z_min + sim_z_max)),
            step=1.0,
        )
    )
    show_potential = c5.checkbox("Show φ(x,z) slice", value=True)
    show_potential_volume = c6.checkbox(
        "Show 3-D φ isosurfaces",
        value=False,
        help="Adds translucent electrostatic-potential shells reconstructed from the axisymmetric φ(r,z) model. This is a visualization layer only; the transport calculation still uses the same validated interpolator.",
    )
    setup_digest = digital_twin_input_fingerprint()
    field_digest = field_line_input_fingerprint()
    line_cache_key = (
        field_digest,
        line_grid,
        line_extent,
        line_step,
        line_start_z,
        sim_z_min,
        sim_z_max,
    )
    cache = _ss().get("digital_twin_cache")
    if not isinstance(cache, dict):
        cache = {}
        _ss()["digital_twin_cache"] = cache
    reused_paths = cache.get("field_line_key") == line_cache_key
    if reused_paths:
        paths = cache["field_lines"]
    else:
        with st.spinner("Building field-line geometry…"):
            paths = field_line_bundle(
                field,
                z_start_mm=line_start_z,
                transverse_extent_mm=line_extent,
                grid_size=line_grid,
                z_min_mm=sim_z_min,
                z_max_mm=sim_z_max,
                step_mm=line_step,
            )
        cache["field_line_key"] = line_cache_key
        cache["field_lines"] = paths
        cache.pop("scene_key", None)

    detailed = _ss().get("last_detailed")
    if isinstance(detailed, DetailedSimulationResult):
        current_production = bool(_ss().get("production_stopping_rule", True))
        expected_run_id = run_fingerprint(
            production=current_production,
            target_trapped=int(_ss().get("target_trapped", 5000)),
        )
        if detailed.summary.metadata.get("run_fingerprint") != expected_run_id:
            st.warning(
                "The retained proton records belong to a different setup. The current trap, "
                "field, and potential are shown without those paths; run Monte Carlo for this "
                "setup before tracing protons."
            )
            detailed = None
    histories = []
    selected_ids: list[int] = []
    if isinstance(detailed, DetailedSimulationResult) and not detailed.events.empty:
        events = detailed.events
        candidates = events.loc[events["status"] != "invalid", "proton_id"].astype(int).tolist()
        default_candidates = candidates[:1]
        selected_ids = compatible_multiselect(
            "Protons from the last simulation to trace",
            candidates,
            default=default_candidates,
            max_selections=5,
        )
        history_cache = cache.setdefault("histories", {})
        run_id = str(detailed.summary.metadata.get("run_fingerprint", "unidentified"))
        for pid in selected_ids:
            row = events.loc[events["proton_id"] == pid].iloc[0]
            history_key = (
                run_id,
                int(pid),
                setup_digest,
                float(rk_multiplier),
                int(max_field_steps),
            )
            history = history_cache.get(history_key)
            if history is None:
                history = trace_guiding_center_history(
                    np.array([row.x_birth_mm, row.y_birth_mm, row.z_birth_mm], dtype=float),
                    np.array([row.vx_m_s, row.vy_m_s, row.vz_m_s], dtype=float),
                    field,
                    potential,
                    run_configuration,
                    trajectory_mode=trajectory_mode,
                    initialization_mode=init_mode,
                    z_min_mm=sim_z_min,
                    z_max_mm=sim_z_max,
                    time_step_multiplier=rk_multiplier,
                    max_steps=max_field_steps,
                )
                history_cache[history_key] = history
            histories.append(history)
    else:
        st.info(
            "Run an interactive Monte Carlo first to select real sampled protons. The trap and B-field can still be explored below without proton paths."
        )

    event_records = (
        detailed.events
        if isinstance(detailed, DetailedSimulationResult) and not detailed.events.empty
        else None
    )
    result_id = (
        str(detailed.summary.metadata.get("run_fingerprint", ""))
        if isinstance(detailed, DetailedSimulationResult)
        else ""
    )
    scene_key = (
        setup_digest,
        line_cache_key,
        bool(show_potential),
        bool(show_potential_volume),
        result_id,
        tuple(selected_ids),
    )
    reused_scene = cache.get("scene_key") == scene_key
    if reused_scene:
        scene = go.Figure(cache["scene_figure"])
    else:
        scene = trap_scene_figure(
            run_configuration,
            field,
            potential,
            field_lines=paths,
            histories=histories,
            birth_events=event_records,
            show_potential_slice=show_potential,
            show_potential_volume=show_potential_volume,
            z_min_mm=sim_z_min,
            z_max_mm=sim_z_max,
        )
        cache["scene_key"] = scene_key
        cache["scene_figure"] = go.Figure(scene)
    if reused_scene:
        st.caption(
            "Cached 3-D scene reused — the scientific setup and display controls are unchanged."
        )
    elif reused_paths:
        st.caption("Electrode/trajectory scene refreshed; cached magnetic field lines were reused.")
    else:
        st.caption("Digital twin rebuilt because a scientific or display setting changed.")
    wide_plot(scene, key="digital_twin_scene")

    if histories:
        st.markdown("### Live 3-D proton view")
        index = st.selectbox(
            "Trajectory",
            range(len(histories)),
            format_func=lambda i: f"Proton {selected_ids[i]} — {histories[i].status}",
        )
        history = histories[int(index)]
        a1, a2 = st.columns(2)
        max_animation_frames = int(
            a1.slider(
                "Animation frames",
                min_value=20,
                max_value=240,
                value=120,
                step=20,
                key="digital_animation_frames",
            )
        )
        frame_duration = int(
            a2.slider(
                "Playback delay per frame (ms)",
                min_value=10,
                max_value=250,
                value=55,
                step=5,
                key="digital_animation_delay",
            )
        )
        st.caption(
            "The moving object is the proton's **guiding center** used by the simulation. The microscopic cyclotron helix is intentionally not drawn as if it were the tracked numerical trajectory."
        )
        wide_plot(
            animated_trap_scene_figure(
                run_configuration,
                field,
                potential,
                history,
                field_lines=paths,
                show_potential_slice=show_potential,
                show_potential_volume=show_potential_volume,
                z_min_mm=sim_z_min,
                z_max_mm=sim_z_max,
                max_frames=max_animation_frames,
                frame_duration_ms=frame_duration,
            ),
            key="proton_live_trap_animation",
        )
        with st.expander("Show isolated trajectory-only animation", expanded=False):
            wide_plot(
                animated_history_figure(history, max_frames=max_animation_frames),
                key="proton_animation",
            )
        a, b = st.columns(2)
        with a:
            wide_plot(single_proton_velocity_figure(history.data), key="single_velocity")
        with b:
            wide_plot(single_proton_energy_figure(history.data), key="single_energy")
        wide_df(history.data, height=340)
        st.download_button(
            "Download selected guiding-center history CSV",
            history.data.to_csv(index=False),
            file_name=f"proton_{selected_ids[int(index)]}_guiding_center.csv",
            mime="text/csv",
        )


def render_scans() -> None:
    st.subheader("Length and position scans")
    trap_label = "mark_ii" if definition.kind is TrapKind.MARK_II else "mark_iii"
    st.markdown("### Vary the number of central electrodes")
    fixed = electrode_groups(configuration).door
    st.caption(
        f"Door fixed at electrodes {fixed[0]} through {fixed[-1]}. Increasing the length shifts the mirror downstream toward smaller z."
    )
    st.caption(
        "Use fixed trapped-proton targets for production scans. "
        "Fixed-vertex mode remains available for quick exploratory diagnostics."
    )
    max_central = (
        definition.total_electrodes
        - 2 * definition.door_electrodes
        - configuration.door_start_electrode
        + 1
    )
    default_values = (
        list(range(2, min(8, max_central) + 1))
        if definition.kind is TrapKind.MARK_III
        else list(range(3, min(10, max_central) + 1))
    )
    central_values = st.multiselect(
        "Central-electrode values", list(range(1, max_central + 1)), default=default_values
    )
    scan_fixed_trapped = st.checkbox(
        "Production stopping rule: fixed trapped protons", value=True, key="scan_fixed_trapped"
    )
    scan_count = int(
        st.number_input(
            "Trapped target per configuration"
            if scan_fixed_trapped
            else "Vertices per configuration",
            min_value=50,
            value=500,
            step=50,
            key="scan_count",
        )
    )
    compare_to_ideal = st.checkbox(
        "Also run ideal Case 1 and calculate correction factors", value=True
    )
    if compare_to_ideal and same_seed_scan:
        st.warning(
            "Common seeds are useful for sensitivity studies, but the ideal and realistic "
            "source distributions are not event-paired. Correction-factor runs will use an "
            "independent deterministic ideal seed so the displayed uncertainty is valid."
        )
    signature = repr((central_values, scan_count, scan_fixed_trapped, compare_to_ideal))
    if _ss().get("last_scan_params") != signature:
        _ss()["last_scan"] = None
    _ss()["last_scan_params"] = signature
    if st.button("Run quick trap-length scan", type="primary", on_click=choose_run_seed):
        _ss()["last_scan"] = None
        if not central_values:
            st.warning("Choose at least one length.")
            return
        case = current_case()
        try:
            validate_case_configuration(configuration, case)
        except ValueError as exc:
            st.error(f"The selected recipe requires complete measured geometry: {exc}")
            return
        field = active_field(case)
        profile, _, _, _, scan_fit = active_beam_profile(case)
        rows: list[dict[str, Any]] = []
        bar = st.progress(0.0)
        values = sorted(int(v) for v in central_values)
        for idx, central_value in enumerate(values):
            entered_config_i = TrapConfiguration(
                definition,
                central_electrodes=central_value,
                door_start_electrode=configuration.door_start_electrode,
                electrode_lengths_mm=configuration.electrode_lengths_mm,
                separations_mm=configuration.separations_mm,
                dimension_source=configuration.dimension_source,
            )
            config_i = configuration_for_case(entered_config_i, case)
            potential_i = _build_potential_cached(
                POTENTIAL_MODEL_REVISION,
                definition.kind.value,
                definition.total_electrodes,
                definition.door_electrodes,
                definition.electrode_length_mm,
                definition.separation_mm,
                definition.inner_radius_mm,
                definition.downstream_edge_mm,
                definition.applied_voltage_v,
                config_i.central_electrodes,
                config_i.door_start_electrode,
                config_i.electrode_lengths_mm,
                config_i.separations_mm,
                potential_radius_step,
                potential_z_step,
                sim_z_min,
                sim_z_max,
                min(potential_max_radius, definition.inner_radius_mm - 0.01),
                bertram_series_modes,
                bertram_chunk_size,
            )
            run_seed = seed if same_seed_scan else seed + 2 * idx
            selected_context = SimulationContext(
                field=field, potential=potential_i, beam_profile=profile
            )
            if scan_fixed_trapped:
                selected = run_until_trapped(
                    config_i,
                    case_id,
                    selected_context,
                    scan_count,
                    settings_for(scan_count, run_seed=run_seed),
                    batch_size=min(production_batch_size, max(1_000, scan_count)),
                    case_override=case,
                )
            else:
                selected = run_detailed_simulation(
                    config_i,
                    case_id,
                    selected_context,
                    settings_for(scan_count, run_seed=run_seed),
                    case_override=case,
                ).summary
            log_scan(
                selected,
                config_i,
                case,
                potential_i,
                scan_fit,
                "Length",
                scan_count,
                scan_fixed_trapped,
                profile,
            )
            positions = well_geometry(config_i)
            groups = electrode_groups(config_i)
            row: dict[str, Any] = {
                "central_electrodes": central_value,
                "door_ids": ",".join(map(str, groups.door)),
                "mirror_ids": ",".join(map(str, groups.mirror)),
                "door_low_mm": positions.door_low_mm,
                "door_high_mm": positions.door_high_mm,
                "mirror_low_mm": positions.mirror_low_mm,
                "mirror_high_mm": positions.mirror_high_mm,
                "well_center_mm": positions.center_mm,
                "angle_rad": divergence_value if case.divergent_beam else 0.0,
                "radius_limit_mm": radius_limit if profile else 0.0,
                "excluded_probability": profile.excluded_probability if profile else 0.0,
                "trap": definition.kind.value,
                "setup": scientific_input_fingerprint(),
                "shared_seeds": same_seed_scan,
                "seed": run_seed,
                "policy": source_domain_mode.value,
                "door": config_i.door_start_electrode,
                "profile": probability_convention,
                "stopping_rule": "fixed trapped" if scan_fixed_trapped else "fixed vertices",
                "rejected": selected.metadata.get("field_domain_rejected_proposals", 0),
                "selected_fraction": selected.trapped_fraction,
                "selected_uncertainty": selected.statistical_uncertainty,
                "selected_trapped": selected.trapped,
                "selected_vertices": selected.vertices,
                "selected_numerical_failures": selected.invalid,
            }
            if compare_to_ideal:
                ideal_case = get_case(definition.kind, 1)
                ideal_field = UniformMagneticField(uniform_field_strength)
                ideal_config = configuration_for_case(
                    TrapConfiguration(
                        definition,
                        central_electrodes=central_value,
                        door_start_electrode=config_i.door_start_electrode,
                    ),
                    ideal_case,
                )
                ideal_potential = _build_potential_cached(
                    POTENTIAL_MODEL_REVISION,
                    definition.kind.value,
                    definition.total_electrodes,
                    definition.door_electrodes,
                    definition.electrode_length_mm,
                    definition.separation_mm,
                    definition.inner_radius_mm,
                    definition.downstream_edge_mm,
                    definition.applied_voltage_v,
                    ideal_config.central_electrodes,
                    ideal_config.door_start_electrode,
                    None,
                    None,
                    potential_radius_step,
                    potential_z_step,
                    sim_z_min,
                    sim_z_max,
                    min(potential_max_radius, definition.inner_radius_mm - 0.01),
                    bertram_series_modes,
                    bertram_chunk_size,
                )
                ideal_context = SimulationContext(
                    field=ideal_field, potential=ideal_potential, beam_profile=None
                )
                ideal_seed = run_seed + 1 if compare_to_ideal else run_seed
                if scan_fixed_trapped:
                    ideal = run_until_trapped(
                        ideal_config,
                        1,
                        ideal_context,
                        scan_count,
                        settings_for(scan_count, run_seed=ideal_seed),
                        batch_size=min(production_batch_size, max(1_000, scan_count)),
                    )
                else:
                    ideal = run_detailed_simulation(
                        ideal_config,
                        1,
                        ideal_context,
                        settings_for(scan_count, run_seed=ideal_seed),
                    ).summary
                log_scan(
                    ideal,
                    ideal_config,
                    ideal_case,
                    ideal_potential,
                    None,
                    "Ideal reference",
                    scan_count,
                    scan_fixed_trapped,
                )
                row.update(
                    {
                        "ideal_field_t": uniform_field_strength,
                        "ideal_seed": ideal_seed,
                        "ideal_fraction": ideal.trapped_fraction,
                        "ideal_trapped": ideal.trapped,
                        "ideal_vertices": ideal.vertices,
                        "ideal_numerical_failures": ideal.invalid,
                    }
                )
                if (
                    selected.trapped > 0
                    and ideal.trapped > 0
                    and not (selected.invalid or ideal.invalid)
                ):
                    row["correction_factor"] = float(
                        correction_factor(
                            np.array([ideal.trapped]),
                            np.array([ideal.vertices]),
                            np.array([selected.trapped]),
                            np.array([selected.vertices]),
                        )[0]
                    )
                    row["correction_uncertainty"] = float(
                        fraction_ratio_uncertainty(
                            np.array([ideal.trapped]),
                            np.array([ideal.vertices]),
                            np.array([selected.trapped]),
                            np.array([selected.vertices]),
                            stopping_rule=(
                                "fixed_trapped_count" if scan_fixed_trapped else "fixed_vertices"
                            ),
                        )[0]
                    )
                    row["correction_uncertainty_basis"] = (
                        "independent fixed-trapped runs"
                        if scan_fixed_trapped
                        else "independent fixed-vertex runs"
                    )
            rows.append(row)
            bar.progress((idx + 1) / max(1, len(values)))
        scan = pd.DataFrame(rows)
        _ss()["last_scan"] = scan

    scan = _ss().get("last_scan")
    if isinstance(scan, pd.DataFrame) and not scan.empty:
        failure_columns = [
            column for column in scan.columns if column.endswith("numerical_failures")
        ]
        if failure_columns and int(scan[failure_columns].to_numpy().sum()) > 0:
            st.error(
                "A trajectory at one or more selected trap lengths left the supplied numerical "
                "domain. This is not a 'one-point correction' rule: repair the field/potential "
                "coverage and rerun before fitting or calculating a correction."
            )
        fig = px.scatter(
            scan,
            x="central_electrodes",
            y="selected_fraction",
            error_y="selected_uncertainty",
            title="Simulated Np/Nn proxy = trapped fraction versus central electrodes",
        )
        fig.update_traces(mode="lines+markers")
        if len(scan) >= 2 and not scan[failure_columns].to_numpy().any():
            coeff = np.polyfit(scan["central_electrodes"], scan["selected_fraction"], 1)
            fit = np.polyval(coeff, scan["central_electrodes"])
            fig.add_trace(
                go.Scatter(x=scan["central_electrodes"], y=fit, mode="lines", name="Linear fit")
            )
            scan = scan.copy()
            scan["linear_residual"] = scan["selected_fraction"] - fit
        wide_plot(fig, key="scan_linearity")
        if "linear_residual" in scan:
            residual = px.scatter(
                scan,
                x="central_electrodes",
                y="linear_residual",
                title="Residual from linear Np/Nn trend",
            )
            residual.add_hline(y=0)
            wide_plot(residual, key="scan_residual")
        if "correction_factor" in scan:
            cf = px.scatter(
                scan,
                x="central_electrodes",
                y="correction_factor",
                error_y="correction_uncertainty",
                title="Quick-scan ideal / selected correction factor",
            )
            cf.update_traces(mode="lines+markers")
            wide_plot(cf, key="scan_correction")
        wide_df(six_decimal_display(scan))
        st.download_button(
            "Download scan CSV",
            scan.to_csv(index=False),
            file_name="proton_trap_length_scan.csv",
            mime="text/csv",
        )

    st.markdown("### Live electrode-position (slosh) scan")
    slosh_central = 3 if definition.kind is TrapKind.MARK_II else 2
    slosh_door_count = definition.door_electrodes
    last_start = definition.total_electrodes - (2 * slosh_door_count + slosh_central) + 1
    if last_start < 1:
        st.warning("This layout has too few electrodes for the standard position scan.")
        return
    if any(item > last_start for item in _ss().get("slosh_positions", [])):
        _ss().pop("slosh_positions", None)
    st.caption(
        f"Moves the complete {slosh_door_count}-{slosh_central}-{slosh_door_count} well by "
        "one electrode at a time. Electrode IDs and physical z boundaries are rebuilt from "
        "the active individual length/spacer table at every position."
    )
    slosh_positions = st.multiselect(
        "Door starting electrodes",
        options=list(range(1, last_start + 1)),
        default=list(range(1, last_start + 1)),
        key="slosh_positions",
        format_func=lambda start: (
            electrode_groups(
                TrapConfiguration(
                    definition,
                    central_electrodes=slosh_central,
                    door_start_electrode=int(start),
                )
            ).label
        ),
    )
    slosh_fixed_trapped = st.checkbox(
        "Slosh production stopping rule: fixed trapped protons",
        value=True,
        key="slosh_fixed_trapped",
    )
    slosh_count = int(
        st.number_input(
            "Trapped target per slosh position"
            if slosh_fixed_trapped
            else "Vertices per slosh position",
            min_value=50,
            value=500,
            step=50,
            key="slosh_count",
        )
    )
    signature = repr((slosh_positions, slosh_count, slosh_fixed_trapped))
    if _ss().get("last_slosh_scan_params") != signature:
        _ss()["last_slosh_scan"] = None
    _ss()["last_slosh_scan_params"] = signature
    if st.button(
        "Run live electrode-position scan", key="slosh_scan_button", on_click=choose_run_seed
    ):
        _ss()["last_slosh_scan"] = None
        case = current_case()
        try:
            validate_case_configuration(configuration, case)
        except ValueError as exc:
            st.error(f"The selected recipe requires complete measured geometry: {exc}")
            return
        field = active_field(case)
        profile, _, _, _, scan_fit = active_beam_profile(case)
        rows: list[dict[str, Any]] = []
        if not slosh_positions:
            st.warning("Choose a door position to begin.")
            return
        positions = sorted(int(value) for value in slosh_positions)
        progress = st.progress(0.0)
        for idx, start in enumerate(positions):
            entered = TrapConfiguration(
                definition,
                central_electrodes=slosh_central,
                door_start_electrode=start,
                electrode_lengths_mm=configuration.electrode_lengths_mm,
                separations_mm=configuration.separations_mm,
                dimension_source=configuration.dimension_source,
            )
            config_i = configuration_for_case(entered, case)
            potential_i = active_potential(config_i)
            run_seed = seed if same_seed_scan else seed + 2 * idx
            slosh_context = SimulationContext(
                field=field, potential=potential_i, beam_profile=profile
            )
            if slosh_fixed_trapped:
                result = run_until_trapped(
                    config_i,
                    case_id,
                    slosh_context,
                    slosh_count,
                    settings_for(slosh_count, run_seed=run_seed),
                    batch_size=min(production_batch_size, max(1_000, slosh_count)),
                    case_override=case,
                )
            else:
                result = run_detailed_simulation(
                    config_i,
                    case_id,
                    slosh_context,
                    settings_for(slosh_count, run_seed=run_seed),
                    case_override=case,
                ).summary
            log_scan(
                result,
                config_i,
                case,
                slosh_context.potential,
                scan_fit,
                "Position",
                slosh_count,
                slosh_fixed_trapped,
                profile,
            )
            metadata = result.metadata
            rows.append(
                {
                    "rejected": result.metadata.get("field_domain_rejected_proposals", 0),
                    "policy": source_domain_mode.value,
                    "door_start_electrode": start,
                    "central_start_electrode": start + slosh_door_count,
                    "angle_rad": divergence_value if case.divergent_beam else 0.0,
                    "radius_limit_mm": radius_limit if profile else 0.0,
                    "excluded_probability": profile.excluded_probability if profile else 0.0,
                    "configuration": metadata["trap_configuration"],
                    "electrode_groups": metadata["electrode_group_label"],
                    "door_electrodes": ",".join(map(str, metadata["door_electrode_ids"])),
                    "central_electrodes": ",".join(map(str, metadata["central_electrode_ids"])),
                    "mirror_electrodes": ",".join(map(str, metadata["mirror_electrode_ids"])),
                    "mirror_low_mm": metadata["mirror_low_mm"],
                    "mirror_high_mm": metadata["mirror_high_mm"],
                    "central_low_mm": metadata["central_low_mm"],
                    "central_high_mm": metadata["central_high_mm"],
                    "door_low_mm": metadata["door_low_mm"],
                    "door_high_mm": metadata["door_high_mm"],
                    "vertices": result.vertices,
                    "trapped": result.trapped,
                    "untrapped": result.escaped_upstream + result.escaped_downstream,
                    "numerical_failures": result.invalid,
                    "trapped_fraction": result.trapped_fraction,
                    "statistical_uncertainty": result.statistical_uncertainty,
                    "seed": run_seed,
                }
            )
            progress.progress((idx + 1) / max(1, len(positions)))
        _ss()["last_slosh_scan"] = pd.DataFrame(rows)

    slosh_scan = _ss().get("last_slosh_scan")
    if isinstance(slosh_scan, pd.DataFrame) and not slosh_scan.empty:
        if int(slosh_scan["numerical_failures"].sum()) > 0:
            st.error(
                "At least one slosh position contains a numerical-domain failure. Resolve it "
                "before comparing positions."
            )
        use_center = (
            st.radio(
                "Position axis",
                ["First grounded electrode", "First door electrode"],
                horizontal=True,
                key="position_axis",
            )
            == "First grounded electrode"
        )
        slosh_figure = px.line(
            slosh_scan,
            x="central_start_electrode" if use_center else "door_start_electrode",
            y="trapped_fraction",
            error_y="statistical_uncertainty",
            markers=True,
            hover_data=["electrode_groups", "central_low_mm", "central_high_mm"],
            title="Trapped fraction as the fixed-size well moves through the electrode stack",
        )
        slosh_figure.update_xaxes(
            dtick=1, title="First grounded electrode" if use_center else "First door electrode"
        )
        wide_plot(slosh_figure, key="live_slosh_scan")
        wide_df(six_decimal_display(slosh_scan), height=380)
        st.download_button(
            "Download live slosh scan CSV",
            slosh_scan.to_csv(index=False),
            file_name="proton_trap_electrode_position_scan.csv",
            mime="text/csv",
        )

    if REFERENCE_TABLES_AVAILABLE:
        with st.expander("Private reference Monte Carlo outcome table"):
            wide_df(load_outcomes(trap_label), height=420)
        with st.expander("Private reference trap-position (slosh) table"):
            st.caption("Mark II uses the archived 3-3-3 scan and Mark III the archived 2-2-2 scan.")
            wide_df(load_slosh_outcomes(trap_label), height=340)

    st.markdown("### Field and beam sensitivity")
    st.caption(
        "B₀ uses a uniform field and B₁ reads the mapped field. The line source is r₀ and the image profile is r₁. Each row compares with the same B₀r₀ run, so the ratios share its statistical error."
    )
    scenario_count = int(
        st.number_input(
            "Vertices per exploratory scenario",
            min_value=10,
            value=500,
            step=50,
            key="scenario_count",
        )
    )
    scenario_divergent = st.checkbox(
        "Use current divergence for realistic-beam scenarios", value=True, key="scenario_divergent"
    )
    signature = repr((scenario_count, scenario_divergent))
    if _ss().get("scenario_matrix_params") != signature:
        _ss()["scenario_matrix"] = None
    _ss()["scenario_matrix_params"] = signature
    if st.button(
        "Run B₀/B₁ × r₀/r₁ scenario matrix", key="scenario_matrix_button", on_click=choose_run_seed
    ):
        _ss()["scenario_matrix"] = None
        calculated_field = load_calculated_field()
        uniform_field = UniformMagneticField(uniform_field_strength)
        profile_case = MonteCarloCase(
            case_id=99,
            field_mode=FieldMode.CALCULATED,
            beam_mode=BeamMode.PROFILE,
            divergent_beam=bool(scenario_divergent),
            length_mode=LengthMode.UNIFORM
            if configuration.dimension_source == DimensionSource.NOMINAL
            else LengthMode.MEASURED,
            description="scenario table beam profile",
        )
        scenario_configuration = configuration_for_case(configuration, profile_case)
        potential = active_potential(scenario_configuration)
        profile, _, _, _, scan_fit = active_beam_profile(profile_case)
        scenarios = [
            ("B0r0", FieldMode.UNIFORM, BeamMode.LINE, False, uniform_field, None),
            (
                "B0r1",
                FieldMode.UNIFORM,
                BeamMode.PROFILE,
                bool(scenario_divergent),
                uniform_field,
                profile,
            ),
            ("B1r0", FieldMode.CALCULATED, BeamMode.LINE, False, calculated_field, None),
            (
                "B1r1",
                FieldMode.CALCULATED,
                BeamMode.PROFILE,
                bool(scenario_divergent),
                calculated_field,
                profile,
            ),
        ]
        scenario_rows: list[dict[str, Any]] = []
        scenario_summaries: dict[str, Any] = {}
        progress = st.progress(0.0)
        for idx, (label, fmode, bmode, divergent, field_obj, beam_obj) in enumerate(scenarios):
            scenario_case = MonteCarloCase(
                case_id=99,
                field_mode=fmode,
                beam_mode=bmode,
                divergent_beam=divergent,
                length_mode=LengthMode.UNIFORM
                if configuration.dimension_source == DimensionSource.NOMINAL
                else LengthMode.MEASURED,
                description=f"{label}: {'uniform' if fmode is FieldMode.UNIFORM else 'calculated'} B; {'line' if bmode is BeamMode.LINE else 'realistic'} beam",
            )
            scenario_context = SimulationContext(
                field=field_obj, potential=potential, beam_profile=beam_obj
            )
            scenario_seed = seed + idx
            result = run_detailed_simulation(
                scenario_configuration,
                99,
                scenario_context,
                settings_for(scenario_count, run_seed=scenario_seed),
                case_override=scenario_case,
            ).summary
            log_scan(
                result,
                scenario_configuration,
                scenario_case,
                potential,
                scan_fit,
                label,
                scenario_count,
                False,
                beam_obj,
            )
            scenario_summaries[label] = result
            scenario_rows.append(
                {
                    "scenario": label,
                    "field": fmode.value,
                    "beam": bmode.value,
                    "divergent": divergent,
                    "trapped": result.trapped,
                    "untrapped": result.escaped_upstream + result.escaped_downstream,
                    "numerical_failures": result.invalid,
                    "vertices": result.vertices,
                    "trapped_fraction": result.trapped_fraction,
                    "fraction_uncertainty": result.statistical_uncertainty,
                }
            )
            progress.progress((idx + 1) / len(scenarios))
        baseline = scenario_summaries["B0r0"]
        for row in scenario_rows:
            target = scenario_summaries[row["scenario"]]
            if (
                baseline.trapped > 0
                and target.trapped > 0
                and not (baseline.invalid or target.invalid)
            ):
                correction = float(
                    correction_factor(
                        np.array([baseline.trapped]),
                        np.array([baseline.vertices]),
                        np.array([target.trapped]),
                        np.array([target.vertices]),
                    )[0]
                )
                correction_unc = float(
                    fraction_ratio_uncertainty(
                        np.array([baseline.trapped]),
                        np.array([baseline.vertices]),
                        np.array([target.trapped]),
                        np.array([target.vertices]),
                        stopping_rule="fixed_vertices",
                    )[0]
                )
                source_ratio = 1.0 / correction
                source_ratio_unc = float(
                    fraction_ratio_uncertainty(
                        np.array([target.trapped]),
                        np.array([target.vertices]),
                        np.array([baseline.trapped]),
                        np.array([baseline.vertices]),
                        stopping_rule="fixed_vertices",
                    )[0]
                )
                if target is baseline:
                    source_ratio_unc = correction_unc = 0.0
                row["source_ratio_scenario_over_B0r0"] = source_ratio
                row["source_ratio_uncertainty"] = source_ratio_unc
                row["inverse_correction_B0r0_over_scenario"] = correction
                row["inverse_correction_uncertainty"] = correction_unc
        scenario_frame = pd.DataFrame(scenario_rows)
        _ss()["scenario_matrix"] = scenario_frame

    scenario_frame = _ss().get("scenario_matrix")
    if isinstance(scenario_frame, pd.DataFrame) and not scenario_frame.empty:
        if int(scenario_frame["numerical_failures"].sum()) > 0:
            st.error("At least one scenario has numerical failures; do not use its ratio.")
        wide_df(six_decimal_display(scenario_frame))
        scenario_fig = px.bar(
            scenario_frame,
            x="scenario",
            y="trapped_fraction",
            error_y="fraction_uncertainty",
            color="scenario",
            title="B₀/B₁ × r₀/r₁ trapped-fraction comparison",
        )
        wide_plot(scenario_fig, key="scenario_matrix_plot")
        st.download_button(
            "Download scenario matrix CSV",
            scenario_frame.to_csv(index=False),
            file_name="source_scenario_matrix.csv",
            mime="text/csv",
        )

    st.markdown("### Repeat-simulation stability study")
    st.caption(
        "Repeat the Monte Carlo with controlled seeds to quantify run-to-run stability. Choose up to 200 repetitions and export every summary row."
    )
    r1, r2 = st.columns(2)
    repeat_count = int(
        r1.number_input(
            "Number of repeats", min_value=2, max_value=200, value=10, step=1, key="repeat_count"
        )
    )
    repeat_vertices = int(
        r2.number_input(
            "Vertices per repeat", min_value=10, value=500, step=50, key="repeat_vertices"
        )
    )
    repeat_seed_policy = st.selectbox(
        "Repeat-run seed policy",
        ["Independent deterministic seeds (seed + repeat index)", "Same seed every repeat"],
        help="Independent deterministic seeds preserve reproducibility while generating a distinct event stream for each repeat.",
        key="repeat_seed_policy",
    )
    signature = repr((repeat_count, repeat_vertices, repeat_seed_policy))
    if _ss().get("repeat_simulation_params") != signature:
        _ss()["repeat_simulation"] = None
    _ss()["repeat_simulation_params"] = signature
    if st.button(
        "Run repeated Monte Carlo", key="repeat_simulation_button", on_click=choose_run_seed
    ):
        _ss()["repeat_simulation"] = None
        case = current_case()
        _validate_run_requirements(case)
        run_configuration = configuration_for_case(configuration, case)
        field = active_field(case)
        potential = active_potential(run_configuration)
        profile, _, _, _, scan_fit = active_beam_profile(case)
        rows: list[dict[str, Any]] = []
        progress = st.progress(0.0)
        for idx in range(repeat_count):
            run_seed = seed if repeat_seed_policy.startswith("Same") else seed + 2 * idx
            summary = run_detailed_simulation(
                run_configuration,
                case_id,
                SimulationContext(field=field, potential=potential, beam_profile=profile),
                settings_for(repeat_vertices, run_seed=run_seed),
                case_override=case,
            ).summary
            log_scan(
                summary,
                run_configuration,
                case,
                potential,
                scan_fit,
                "Repeat",
                repeat_vertices,
                False,
                profile,
            )
            rows.append(
                {
                    "repeat": idx + 1,
                    "seed": run_seed,
                    "trapped": summary.trapped,
                    "untrapped": summary.escaped_upstream + summary.escaped_downstream,
                    "invalid": summary.invalid,
                    "trapped_fraction": summary.trapped_fraction,
                }
            )
            progress.progress((idx + 1) / repeat_count)
        _ss()["repeat_simulation"] = pd.DataFrame(rows)

    repeat_frame = _ss().get("repeat_simulation")
    if isinstance(repeat_frame, pd.DataFrame) and not repeat_frame.empty:
        c1, c2, c3 = st.columns(3)
        c1.metric("Mean trapped count", f"{repeat_frame['trapped'].mean():.3f}")
        c2.metric("SD trapped count", f"{repeat_frame['trapped'].std(ddof=1):.3f}")
        c3.metric("Mean trapped fraction", f"{repeat_frame['trapped_fraction'].mean():.6f}")
        repeat_fig = px.histogram(
            repeat_frame,
            x="trapped",
            nbins=min(30, max(5, len(repeat_frame) // 2)),
            title="Distribution of trapped-proton counts over repeated runs",
        )
        wide_plot(repeat_fig, key="repeat_histogram")
        wide_df(six_decimal_display(repeat_frame), height=320)
        st.download_button(
            "Download repeated-run CSV",
            repeat_frame.to_csv(index=False),
            file_name="repeat_simulation.csv",
            mime="text/csv",
        )


def render_setup() -> None:
    st.subheader("Setup, environment, and compatibility diagnostics")
    diagnostics = {
        "application_version": APP_VERSION,
        "python_executable": executable,
        "python_version": sys.version.split()[0],
        "numpy": np.__version__,
        "streamlit": getattr(st, "__version__", "unknown"),
        "private_validation_data_available": private_available,
        "project_root": str(ROOT),
    }
    wide_df(pd.DataFrame([diagnostics]))
    if global_conda:
        st.warning(
            "This manually started session uses global Anaconda. The application launchers "
            "create and select the project .venv automatically; close this session and use "
            "run_dashboard.command on macOS/Linux or run_dashboard.bat on Windows."
        )
    elif running_project_venv:
        st.success("Project interpreter ready: the repository .venv is active.")
    else:
        st.info(
            "A non-Anaconda interpreter is active. For the most reproducible setup, use the "
            "supplied launcher so the repository .venv is created and selected automatically."
        )
    st.markdown("### Start the dashboard")
    st.code(
        """./run_dashboard.command""",
        language="bash",
    )
    st.markdown(
        "The launcher creates an isolated environment on first use, verifies the installation, and starts the application with the same Python interpreter."
    )
    st.download_button(
        "Download current configuration JSON",
        configuration_json(),
        file_name="proton_trap_run_configuration.json",
        mime="application/json",
    )


def render_rates():
    from app.worksheet import worksheet

    trap = definition.kind.value
    reference = None
    worksheet(
        trap,
        definition.total_electrodes - 2 * definition.door_electrodes,
        _ss().get("last_scan"),
        reference,
    )


renderers = {
    "Rate ratios": render_rates,
    "Overview": render_overview,
    "Electrostatic potential": render_potential,
    "Magnetic field": render_field,
    "Beam laboratory": render_beam,
    "Recoil spectrum": render_recoil,
    "Monte Carlo": render_simulation,
    "3-D trap scene": render_digital_twin,
    "Scans & corrections": render_scans,
    "Setup & diagnostics": render_setup,
}

if geometry_error:
    st.error(f"The geometry is invalid: {geometry_error}")
    st.info(
        "Correct the highlighted geometry control in the sidebar. No simulation or plot is evaluated with fallback values."
    )
else:
    try:
        recipe = current_case()
        if (
            recipe.length_mode == LengthMode.MEASURED
            and configuration.dimension_source == DimensionSource.NOMINAL
            and page not in ("Validation", "Rate ratios", "Setup & diagnostics")
        ):
            st.warning(
                "This case needs individual dimensions. Choose the individual measured table in Trap geometry and check every value, or select a uniform-length case."
            )
            st.stop()
        field_name = (
            f"Uniform {uniform_field_strength:g} T"
            if recipe.field_mode == FieldMode.UNIFORM
            else calculated_field_source
        )
        beam_name = (
            "Line source"
            if recipe.beam_mode == BeamMode.LINE
            else beam_source_label
            + (
                " (area weighted)"
                if probability_convention == "area_weighted"
                else " (circular mean)"
            )
        )
        st.caption(
            f"{definition.kind.label}   /   {selected_case_name.split(' — ')[0] if recipe_mode == PRESET_SCENARIO else 'Custom'}   /   {field_name}   /   {beam_name}"
        )
        if recipe.beam_mode == BeamMode.PROFILE:
            if recipe.divergent_beam and not 0 <= divergence_value < np.pi / 2:
                raise ValueError(
                    "The radii imply an invalid divergence. Check the upstream and downstream radii or enter the angle directly."
                )
            angle = divergence_value if recipe.divergent_beam else 0.0
            support = (
                f"r ≤ {radius_limit:g} mm at source" if radius_limit else "Full radial profile"
            )
            st.caption(
                f"{support}   /   reference z = {beam_plane:g} mm   /   applied divergence {angle * 1000:.6f} mrad"
            )
        identity = (scientific_input_fingerprint(), production_batch_size)
        if _ss().get("analysis_setup") != identity:
            for key in ("last_scan", "last_slosh_scan", "scenario_matrix", "repeat_simulation"):
                _ss()[key] = None
        _ss()["analysis_setup"] = identity
        prior = _ss().get("last_detailed")
        if prior is not None:
            expected = run_fingerprint(
                production=bool(_ss().get("production_stopping_rule", True)),
                target_trapped=int(_ss().get("target_trapped", 5000)),
            )
            if prior.summary.metadata.get("run_fingerprint") != expected:
                _ss()["last_detailed"] = None
                st.info("Settings changed. Run Monte Carlo again to refresh the results.")
        if (
            source_domain_mode == SourceDomainMode.CONDITIONAL
            and recipe.field_mode == FieldMode.CALCULATED
        ):
            st.warning(
                "Conditional sampling is on. Out-of-domain proposals are replaced. Check the rejection count before comparing results."
            )
        renderers[page]()
        if page == "Scans & corrections":
            _ss()["analysis_setup"] = (scientific_input_fingerprint(), production_batch_size)
    except ValueError as exc:
        st.warning(str(exc))
    except Exception as exc:
        st.error(f"This workspace could not be rendered with the current inputs: {exc}")
        st.caption(
            "Check the highlighted control or try the bundled example. Setup & diagnostics lists the active Python environment."
        )
        if st.checkbox("Show technical traceback", value=False):
            st.exception(exc)
