from __future__ import annotations

import pytest

from bl2_trap.configuration_io import non_null_widget_updates, object_section


def test_object_section_accepts_missing_and_null_optional_sections() -> None:
    assert object_section({}, "beam") == {}
    assert object_section({"beam": None}, "beam") == {}
    assert object_section({"beam": {"frame": 2}}, "beam") == {"frame": 2}


def test_object_section_rejects_non_object_json() -> None:
    with pytest.raises(ValueError, match="must be a JSON object"):
        object_section({"beam": [1, 2]}, "beam")


def test_null_optional_values_do_not_overwrite_widget_defaults() -> None:
    imported = {"beam_tiff_frame_index": None, "seed": 711, "unused": "ignored"}
    mapping = {"beam_tiff_frame_index": "beam_tiff_frame_index", "seed": "seed"}
    assert non_null_widget_updates(imported, mapping) == {"seed": 711}
