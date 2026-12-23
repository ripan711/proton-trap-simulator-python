"""Defensive helpers for importing user-edited run-configuration JSON."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any


def object_section(payload: Mapping[str, Any], name: str) -> dict[str, Any]:
    """Return one optional JSON object, rejecting a value of the wrong type."""
    value = payload.get(name, {})
    if value is None:
        return {}
    if not isinstance(value, Mapping):
        raise ValueError(f"{name!r} must be a JSON object")
    return dict(value)


def non_null_widget_updates(
    section: Mapping[str, Any], mapping: Mapping[str, str]
) -> dict[str, Any]:
    """Map imported keys to widget keys without applying inactive ``null`` values.

    Optional controls are serialized as JSON ``null`` when they are inactive.
    A number input cannot accept ``None``; treating null as "leave the current
    value unchanged" makes downloaded, hand-edited configurations safe to
    re-import while retaining strict validation at the widget/model layer.
    """
    return {
        state_key: section[source_key]
        for source_key, state_key in mapping.items()
        if source_key in section and section[source_key] is not None
    }
