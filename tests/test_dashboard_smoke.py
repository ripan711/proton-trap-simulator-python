from __future__ import annotations

import importlib.util
import sys
import types
from collections.abc import Callable
from pathlib import Path
from typing import Any


class _Context:
    def __init__(self, owner: _StreamlitStub | None = None) -> None:
        self.owner = owner

    def __enter__(self) -> _Context:
        return self

    def __exit__(self, *args: object) -> None:
        return None

    def progress(self, value: float) -> None:
        del value

    def __getattr__(self, name: str) -> Callable[..., Any]:
        if self.owner is not None:
            candidate = getattr(self.owner, name, None)
            if callable(candidate):
                return candidate
        return lambda *args, **kwargs: None


class _Sidebar(_Context):
    def __init__(self, owner: _StreamlitStub) -> None:
        super().__init__(owner)

    def expander(self, *args: object, **kwargs: object) -> _Context:
        del args, kwargs
        return _Context(self.owner)

    def button(self, *args: object, **kwargs: object) -> bool:
        del args, kwargs
        return False

    def checkbox(self, label: str, value: bool = False, **kwargs: Any) -> bool:
        del label, kwargs
        return value

    def file_uploader(self, *args: object, **kwargs: object) -> None:
        del args, kwargs
        return None

    def selectbox(self, label: str, options: list[Any], **kwargs: Any) -> Any:
        del label, kwargs
        return options[0]

    def slider(self, label: str, *args: Any, **kwargs: Any) -> Any:
        del label
        if "value" in kwargs:
            return kwargs["value"]
        # Streamlit positional form: min_value, max_value, value, step.
        return args[2] if len(args) >= 3 else (args[0] if args else 0)

    def number_input(self, label: str, **kwargs: Any) -> Any:
        del label
        key = kwargs.get("key")
        if key is not None and key in self.owner.session_state:
            return self.owner.session_state[key]
        value = kwargs.get("value", kwargs.get("min_value", 0))
        if key is not None:
            self.owner.session_state[key] = value
        return value

    def caption(self, *args: object, **kwargs: object) -> None:
        del args, kwargs

    def radio(self, label: str, options: list[Any], **kwargs: Any) -> Any:
        del label, kwargs
        if self.owner.workspace in options:
            return self.owner.workspace
        return options[0]


class _StreamlitStub(types.ModuleType):
    def __init__(self, *, workspace: str = "Overview") -> None:
        super().__init__("streamlit")
        self.workspace = workspace
        self.sidebar = _Sidebar(self)
        self.session_state: dict[str, Any] = {}
        self.errors: list[str] = []

    @staticmethod
    def _identity_decorator(
        *args: object, **kwargs: object
    ) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
        del args, kwargs
        return lambda function: function

    cache_resource = _identity_decorator
    cache_data = _identity_decorator

    def columns(self, spec: int | list[float], **kwargs: Any) -> list[_Context]:
        del kwargs
        count = spec if isinstance(spec, int) else len(spec)
        return [_Context(self) for _ in range(count)]

    def tabs(self, labels: list[str]) -> list[_Context]:
        return [_Context(self) for _ in labels]

    def selectbox(self, label: str, options: list[Any], **kwargs: Any) -> Any:
        del label
        index = kwargs.get("index", 0)
        key = kwargs.get("key")
        value = options[index]
        if key is not None and key in self.session_state:
            value = self.session_state[key]
        elif key is not None:
            self.session_state[key] = value
        return value

    def checkbox(self, label: str, value: bool = False, **kwargs: Any) -> bool:
        del label
        key = kwargs.get("key")
        if key is not None and key in self.session_state:
            return bool(self.session_state[key])
        if key is not None:
            self.session_state[key] = value
        return value

    def multiselect(
        self, label: str, options: list[Any], default: list[Any] | None = None, **kwargs: Any
    ) -> list[Any]:
        del label, options, kwargs
        return list(default or [])

    def data_editor(self, data: Any, **kwargs: Any) -> Any:
        del kwargs
        return data

    def file_uploader(self, *args: object, **kwargs: object) -> None:
        del args, kwargs
        return None

    def expander(self, *args: object, **kwargs: object) -> _Context:
        del args, kwargs
        return _Context(self)

    def empty(self) -> _Context:
        return _Context(self)

    def download_button(self, *args: object, **kwargs: object) -> bool:
        del args, kwargs
        return False

    def radio(self, label: str, options: list[Any], **kwargs: Any) -> Any:
        del label, kwargs
        return options[0]

    def select_slider(self, label: str, options: list[Any], value: Any, **kwargs: Any) -> Any:
        del label, options, kwargs
        return value

    def number_input(self, label: str, **kwargs: Any) -> Any:
        del label
        key = kwargs.get("key")
        if key is not None and key in self.session_state:
            return self.session_state[key]
        value = kwargs.get("value", kwargs.get("min_value", 0))
        if key is not None:
            self.session_state[key] = value
        return value

    def text_input(self, label: str, value: str = "", **kwargs: Any) -> str:
        del label, kwargs
        return value

    def slider(self, label: str, *args: Any, **kwargs: Any) -> Any:
        del label
        if "value" in kwargs:
            return kwargs["value"]
        return args[2] if len(args) >= 3 else (args[0] if args else 0)

    def image(
        self,
        image: object,
        caption: object = None,
        width: object = None,
        use_column_width: object = None,
        clamp: bool = False,
        channels: str = "RGB",
        output_format: str = "auto",
    ) -> None:
        # Deliberately models the older Streamlit API that triggered the
        # user's PyCharm/Anaconda crash: no use_container_width parameter.
        del image, caption, width, use_column_width, clamp, channels, output_format

    def spinner(self, *args: object, **kwargs: object) -> _Context:
        del args, kwargs
        return _Context(self)

    def progress(self, value: float) -> _Context:
        del value
        return _Context(self)

    def button(self, *args: object, **kwargs: object) -> bool:
        del args, kwargs
        return False

    def error(self, message: object, *args: object, **kwargs: object) -> None:
        del args, kwargs
        self.errors.append(str(message))

    def __getattr__(self, name: str) -> Callable[..., Any]:
        del name
        return lambda *args, **kwargs: None


def test_dashboard_module_executes_with_public_demo_data(monkeypatch: object) -> None:
    # This is a dependency-independent execution smoke test. It checks the entire
    # dashboard module and public data path without pretending to replace a live
    # browser test against Streamlit itself.
    stub = _StreamlitStub()
    # pytest's MonkeyPatch is intentionally accessed dynamically to keep this
    # helper independent of a pytest-only type import.
    monkeypatch.setitem(sys.modules, "streamlit", stub)
    root = Path(__file__).resolve().parents[1]
    path = root / "app" / "streamlit_app.py"
    spec = importlib.util.spec_from_file_location("_bl2_dashboard_smoke", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert not any("workspace could not be rendered" in item.lower() for item in stub.errors)


def test_every_dashboard_workspace_renders_without_caught_exception(monkeypatch: object) -> None:
    workspaces = [
        "Overview",
        "Electrostatic potential",
        "Magnetic field",
        "Beam laboratory",
        "Recoil spectrum",
        "Monte Carlo",
        "3-D trap scene",
        "Scans & corrections",
        "Setup & diagnostics",
    ]
    root = Path(__file__).resolve().parents[1]
    path = root / "app" / "streamlit_app.py"
    for index, workspace in enumerate(workspaces):
        stub = _StreamlitStub(workspace=workspace)
        monkeypatch.setitem(sys.modules, "streamlit", stub)
        spec = importlib.util.spec_from_file_location(f"_bl2_dashboard_workspace_{index}", path)
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        assert not any("workspace could not be rendered" in item.lower() for item in stub.errors), (
            workspace,
            stub.errors,
        )


def test_dashboard_is_presented_as_a_standalone_application() -> None:
    root = Path(__file__).resolve().parents[1]
    source = (root / "app" / "streamlit_app.py").read_text(encoding="utf-8")
    assert "Electrode layout" in source and "electrode_intervals(cfg)" in source
    assert "Historical source audit" not in source
    assert "Segmented Proton Trap Simulation Studio" in source
    assert "event_sampling_mode = EventSamplingMode.THESIS_VALIDATED" in source
    assert 'centroid_method = "gaussian"' in source
    assert "Radius sampling" in source and "probability_convention=probability_convention" in source
    assert '"central": 3' in source
    assert 'state["central"] = 3 if definition.kind is TrapKind.MARK_II else 2' in source
    assert 'href="?article=how-the-simulation-works"' in source

    history_source = source.split("def _history_row", maxsplit=1)[1].split(
        "def record_result", maxsplit=1
    )[0]
    assert '"field_sha256"' not in history_source
    assert '"beam_sha256"' not in history_source
    assert '"applied_door_voltage_v"' in history_source
    assert '"applied_mirror_voltage_v"' in history_source
    assert '"applied_central_electrode_voltage_v"' in history_source
    assert '"calculated_on_axis_door_max_potential_v"' in history_source
    assert '"calculated_on_axis_mirror_max_potential_v"' in history_source
    assert '"calculated_on_axis_center_potential_v"' in history_source
    assert '"door_barrier_above_center_v"' in history_source
    assert '"mirror_barrier_above_center_v"' in history_source
    assert '"automatic_k_max_per_mm"' in history_source
    assert '"automatic_k_samples"' in history_source
    assert '"direct_vs_accelerated_max_difference_v"' in history_source
    assert '"literal_i0_ratio_evaluation"' in history_source
    assert '"beam_file_name"' in history_source
    assert '"beam_background_rois_px"' in history_source
    assert '"complete_event_archive_rows"' in history_source
    assert '"complete_event_archive_file"' in history_source
    assert '"ideal_square_well_center_potential_v"' not in history_source
    assert '"door_electrode_surface_boundary_v"' not in history_source
    assert "Chapter 5" not in history_source

    article = (root / "app" / "method_article.py").read_text(encoding="utf-8")
    for required in (
        "Bertram",
        "Nachtmann",
        "von Neumann",
        "guiding-center",
        "Equal-time guiding-center RK4 transport",
        "negative-binomial",
    ):
        assert required in article

    body, references = article.split('st.markdown("## References")', maxsplit=1)
    assert "Chapter 5" not in body
    assert "dissertation" not in body.lower()
    assert "Chapter 5" in references
    assert article.count('y="130" width="42"') == 16
    assert "All 16 physical segments are shown" in article
    assert '[data-testid="stLatex"] .katex' in article
