from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from bl2_trap.bfield import MagneticField

ROOT = Path(__file__).resolve().parents[1]


def test_synthetic_field_loads_and_interpolates() -> None:
    field = MagneticField.from_directory(ROOT / "data" / "public_demo" / "bfield")
    value = field.vector_t(np.array([0.0, 0.0, 200.0]))
    assert value.shape == (3,)
    assert value[2] > 4.5
    assert field.magnitude_t(np.array([0.0, 0.0, 200.0])) == pytest.approx(np.linalg.norm(value))


def test_y_symmetry_reconstruction() -> None:
    field = MagneticField.from_directory(ROOT / "data" / "public_demo" / "bfield")
    positive = field.vector_t(np.array([3.0, 4.0, 100.0]))
    negative = field.vector_t(np.array([3.0, -4.0, 100.0]))
    assert negative[0] == pytest.approx(positive[0])
    assert negative[1] == pytest.approx(-positive[1])
    assert negative[2] == pytest.approx(positive[2])


def test_transport_domain_keeps_one_transverse_grid_cell_for_rk4_stages() -> None:
    field = MagneticField.from_directory(ROOT / "data" / "public_demo" / "bfield")
    assert field.contains(np.array([7.5, 0.0, 200.0]))
    assert not field.transport_contains(np.array([7.5, 0.0, 200.0]))
    assert field.transport_contains(np.array([6.0, 6.0, 200.0]))


def test_uploaded_field_tables_accept_headers_commas_and_bind_interpolator() -> None:
    from bl2_trap.bfield import MagneticField, load_bfield_upload_rows

    rows = []
    for x in (0.0, 0.001):
        for y in (0.0, 0.001):
            for z in (0.0, 0.001):
                rows.append((x, y, z, x, -y, 4.0 + z, np.nan))
    text = "x,y,z,Bx,By,Bz,B\n" + "\n".join(
        ",".join(f"{value:.9g}" for value in row[:6]) for row in rows
    )
    parsed = load_bfield_upload_rows((("uploaded.csv", text.encode("utf-8")),))
    assert parsed.shape == (8, 6)
    field = MagneticField.from_rows(parsed)
    vector = field.vector_t(np.array([0.5, 0.5, 0.5]))
    assert vector == pytest.approx([0.0005, -0.0005, 4.0005])


def test_nine_source_planes_and_missing_plane(tmp_path):
    from bl2_trap.bfield import load_bfield_rows

    root = ROOT / "data/public_demo/bfield"
    rows, files = load_bfield_rows(root)
    assert len(files) == 9 and rows.shape == (61200, 7)
    field = MagneticField.from_directory(root)
    for index, path in enumerate(files):
        source = np.loadtxt(path)
        assert np.allclose(source[:, 1] * 1000, index)
        np.testing.assert_allclose(field.vector_t(source[:, :3] * 1000), source[:, 3:6], atol=1e-12)
        if index != 4:
            (tmp_path / path.name).touch()
    with pytest.raises(ValueError, match="nine field files"):
        MagneticField.from_directory(tmp_path)


def test_bundled_field_rejects_corrupt_planes(tmp_path):
    from bl2_trap.bfield import load_bfield_rows

    root = ROOT / "data" / "public_demo" / "bfield"
    for plane in root.glob("BL2Bfield*.txt"):
        (tmp_path / plane.name).touch()
    target = tmp_path / "BL2Bfield00.txt"
    source = np.loadtxt(root / target.name)
    for column, value, reason in [
        (0, 0, "grid"),
        (1, 0.002, "y plane"),
        (2, 0.4, "grid"),
        (4, np.nan, "invalid"),
        (5, -1, "axial"),
        (6, 7.0, "magnitude"),
    ]:
        corrupted = source.copy()
        corrupted[0, column] = value
        np.savetxt(target, corrupted)
        with pytest.raises(ValueError, match=reason):
            load_bfield_rows(tmp_path)
