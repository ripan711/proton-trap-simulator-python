"""Magnetic-field data ingestion, validation, symmetry, and interpolation."""

from __future__ import annotations

import io
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.interpolate import RegularGridInterpolator


@dataclass(frozen=True, slots=True)
class BFieldAudit:
    files: int
    points: int
    shape: tuple[int, int, int]
    x_range_m: tuple[float, float]
    y_range_m: tuple[float, float]
    z_range_m: tuple[float, float]
    magnitude_range_t: tuple[float, float]
    max_magnitude_residual_t: float
    duplicate_points: int
    missing_points: int
    nan_count: int

    def as_dict(self) -> dict[str, object]:
        return {
            "files": self.files,
            "points": self.points,
            "shape": self.shape,
            "x_range_m": self.x_range_m,
            "y_range_m": self.y_range_m,
            "z_range_m": self.z_range_m,
            "magnitude_range_t": self.magnitude_range_t,
            "max_magnitude_residual_t": self.max_magnitude_residual_t,
            "duplicate_points": self.duplicate_points,
            "missing_points": self.missing_points,
            "nan_count": self.nan_count,
        }


class MagneticField:
    """Trilinear interpolator for the calculated BL2 magnetic field.

    The uploaded calculation contains y >= 0 only. The negative-y half-space is
    reconstructed using the stated symmetry: Bx and Bz are even in y, By is odd.
    User-facing coordinates are in millimetres; the source grid is in metres.
    """

    def __init__(
        self,
        x_m: np.ndarray,
        y_m: np.ndarray,
        z_m: np.ndarray,
        bx_t: np.ndarray,
        by_t: np.ndarray,
        bz_t: np.ndarray,
        *,
        bounds_error: bool = True,
    ) -> None:
        self.x_m = np.asarray(x_m, dtype=float)
        self.y_m = np.asarray(y_m, dtype=float)
        self.z_m = np.asarray(z_m, dtype=float)
        self.bx_t = np.asarray(bx_t, dtype=float)
        self.by_t = np.asarray(by_t, dtype=float)
        self.bz_t = np.asarray(bz_t, dtype=float)
        expected = (self.x_m.size, self.y_m.size, self.z_m.size)
        for name, array in (("bx", self.bx_t), ("by", self.by_t), ("bz", self.bz_t)):
            if array.shape != expected:
                raise ValueError(f"{name} shape {array.shape} does not match grid {expected}")
        fill_value = np.nan
        self._bounds_error = bounds_error
        kwargs = {"bounds_error": bounds_error, "fill_value": fill_value}
        self._bx = RegularGridInterpolator((self.x_m, self.y_m, self.z_m), self.bx_t, **kwargs)
        self._by = RegularGridInterpolator((self.x_m, self.y_m, self.z_m), self.by_t, **kwargs)
        self._bz = RegularGridInterpolator((self.x_m, self.y_m, self.z_m), self.bz_t, **kwargs)

    @classmethod
    def from_rows(cls, rows: np.ndarray, *, bounds_error: bool = True) -> MagneticField:
        rows = np.asarray(rows, dtype=float)
        if rows.ndim != 2 or rows.shape[1] < 6:
            raise ValueError("rows must have at least six columns: x y z Bx By Bz")
        x = np.unique(rows[:, 0])
        y = np.unique(rows[:, 1])
        z = np.unique(rows[:, 2])
        shape = (x.size, y.size, z.size)
        if min(shape) < 2 or x.size * y.size * z.size != len(rows) or not np.isfinite(rows).all():
            raise ValueError("Expected a complete regular tensor grid with finite values")
        if y[0] != 0:
            raise ValueError(
                "Supply the half map from y = 0 through positive y. Negative y is reflected."
            )
        if rows.shape[1] == 7 and not np.allclose(
            np.linalg.norm(rows[:, 3:6], axis=1), rows[:, 6], rtol=1e-5, atol=1e-9
        ):
            raise ValueError("Field magnitude disagrees with vector components")
        order = np.lexsort((rows[:, 2], rows[:, 1], rows[:, 0]))
        sorted_rows = rows[order]
        coordinates = sorted_rows[:, :3]
        mesh = np.stack(np.meshgrid(x, y, z, indexing="ij"), axis=-1).reshape(-1, 3)
        if coordinates.shape != mesh.shape or not np.allclose(
            coordinates, mesh, atol=1e-12, rtol=0
        ):
            raise ValueError("magnetic-field rows do not form a complete regular tensor grid")
        return cls(
            x,
            y,
            z,
            sorted_rows[:, 3].reshape(shape),
            sorted_rows[:, 4].reshape(shape),
            sorted_rows[:, 5].reshape(shape),
            bounds_error=bounds_error,
        )

    @classmethod
    def from_file(cls, path: str | Path, *, bounds_error: bool = True) -> MagneticField:
        rows = np.loadtxt(path, dtype=float)
        return cls.from_rows(rows, bounds_error=bounds_error)

    @classmethod
    def from_directory(cls, directory: str | Path, *, bounds_error: bool = True) -> MagneticField:
        rows, _ = load_bfield_rows(directory)
        return cls.from_rows(rows, bounds_error=bounds_error)

    def contains(self, xyz_mm: np.ndarray | Iterable[float]) -> np.ndarray | bool:
        """Return whether points lie inside the tabulated field domain."""
        points = np.asarray(xyz_mm, dtype=float)
        scalar = points.ndim == 1
        points = np.atleast_2d(points) * 1e-3
        mask = (
            (points[:, 0] >= self.x_m[0])
            & (points[:, 0] <= self.x_m[-1])
            & (np.abs(points[:, 1]) >= self.y_m[0])
            & (np.abs(points[:, 1]) <= self.y_m[-1])
            & (points[:, 2] >= self.z_m[0])
            & (points[:, 2] <= self.z_m[-1])
        )
        return bool(mask[0]) if scalar else mask

    def transport_contains(self, xyz_mm: np.ndarray | Iterable[float]) -> np.ndarray | bool:
        """Return whether points have one transverse grid cell of RK4 headroom.

        Trilinear interpolation is defined at the outermost nodes, but a point
        born on that boundary has no tabulated neighbor for an outward RK4 stage.
        The Chapter 5 transport therefore starts only inside the one-cell interior
        of a calculated map. Axial boundaries remain the physical escape surfaces.
        """
        points = np.asarray(xyz_mm, dtype=float)
        scalar = points.ndim == 1
        points = np.atleast_2d(points) * 1e-3
        dx = float(np.min(np.diff(self.x_m))) if self.x_m.size > 1 else 0.0
        dy = float(np.min(np.diff(self.y_m))) if self.y_m.size > 1 else 0.0
        mask = (
            (points[:, 0] >= self.x_m[0] + dx)
            & (points[:, 0] <= self.x_m[-1] - dx)
            & (np.abs(points[:, 1]) >= self.y_m[0])
            & (np.abs(points[:, 1]) <= self.y_m[-1] - dy)
            & (points[:, 2] >= self.z_m[0])
            & (points[:, 2] <= self.z_m[-1])
        )
        return bool(mask[0]) if scalar else mask

    def vector_t(self, xyz_mm: np.ndarray | Iterable[float]) -> np.ndarray:
        points = np.asarray(xyz_mm, dtype=float)
        scalar = points.ndim == 1
        points = np.atleast_2d(points)
        if points.shape[1] != 3:
            raise ValueError("xyz_mm must have shape (3,) or (N, 3)")
        points_m = points * 1e-3
        y_sign = np.where(points_m[:, 1] < 0.0, -1.0, 1.0)
        query = points_m.copy()
        query[:, 1] = np.abs(query[:, 1])
        bx = self._bx(query)
        by = self._by(query) * y_sign
        bz = self._bz(query)
        result = np.column_stack((bx, by, bz))
        if self._bounds_error is False and np.isnan(result).any():
            raise ValueError("interpolation produced NaN outside the magnetic-field grid")
        return result[0] if scalar else result

    def magnitude_t(self, xyz_mm: np.ndarray | Iterable[float]) -> np.ndarray | float:
        vector = self.vector_t(xyz_mm)
        magnitude = np.linalg.norm(vector, axis=-1)
        return float(magnitude) if np.ndim(magnitude) == 0 else magnitude

    def axis_profile(self) -> tuple[np.ndarray, np.ndarray]:
        points = np.column_stack((np.zeros_like(self.z_m), np.zeros_like(self.z_m), self.z_m * 1e3))
        return self.z_m * 1e3, np.asarray(self.magnitude_t(points))


class UniformMagneticField:
    """Uniform axial field with the same interface as :class:`MagneticField`."""

    def __init__(self, strength_t: float = 4.57) -> None:
        if strength_t <= 0:
            raise ValueError("strength_t must be positive")
        self.strength_t = float(strength_t)

    def contains(self, xyz_mm: np.ndarray | Iterable[float]) -> np.ndarray | bool:
        points = np.asarray(xyz_mm, dtype=float)
        if points.ndim == 1:
            return True
        return np.ones(points.shape[0], dtype=bool)

    def transport_contains(self, xyz_mm: np.ndarray | Iterable[float]) -> np.ndarray | bool:
        return self.contains(xyz_mm)

    def vector_t(self, xyz_mm: np.ndarray | Iterable[float]) -> np.ndarray:
        points = np.asarray(xyz_mm, dtype=float)
        scalar = points.ndim == 1
        points = np.atleast_2d(points)
        result = np.zeros((points.shape[0], 3), dtype=float)
        result[:, 2] = self.strength_t
        return result[0] if scalar else result

    def magnitude_t(self, xyz_mm: np.ndarray | Iterable[float]) -> np.ndarray | float:
        points = np.asarray(xyz_mm)
        if points.ndim == 1:
            return self.strength_t
        return np.full(points.shape[0], self.strength_t)


def load_bfield_upload_rows(files: Iterable[tuple[str, bytes]]) -> np.ndarray:
    """Parse uploaded whitespace- or comma-delimited field tables.

    Six columns ``x y z Bx By Bz`` and an optional seventh ``|B|`` column are
    accepted. Coordinate units are metres and field units tesla, matching the
    calculated-field format used by :class:`MagneticField`.
    """
    arrays: list[np.ndarray] = []
    for name, content in files:
        try:
            text = content.decode("utf-8-sig")
        except UnicodeDecodeError as exc:
            raise ValueError(f"{name}: field table is not UTF-8 text") from exc
        meaningful = next(
            (
                line
                for line in text.splitlines()
                if line.strip() and not line.lstrip().startswith("#")
            ),
            "",
        )
        delimiter = "," if "," in meaningful else None
        tokens = meaningful.split(",") if delimiter == "," else meaningful.split()
        lines = [
            line for line in text.splitlines() if line.strip() and not line.lstrip().startswith("#")
        ]
        if tokens and tokens[0].strip().lower().startswith("x"):
            lines = lines[1:]
        if not lines:
            raise ValueError(f"{name}: empty field table")
        data = np.loadtxt(io.StringIO("\n".join(lines)), delimiter=delimiter, ndmin=2)
        if data.shape[1] == 7 and not np.allclose(
            np.linalg.norm(data[:, 3:6], axis=1), data[:, 6], rtol=1e-5, atol=1e-9
        ):
            raise ValueError(f"{name}: inconsistent magnetic field magnitude")
        if data.ndim != 2 or data.shape[0] == 0 or data.shape[1] not in {6, 7}:
            raise ValueError(f"{name}: expected columns x y z Bx By Bz [B]")
        if not np.all(np.isfinite(data)):
            raise ValueError(f"{name}: field table contains missing or non-finite values")
        arrays.append(data[:, :6])
    if not arrays:
        raise ValueError("upload one or more magnetic-field tables")
    return np.vstack(arrays)


def field_tables(directory: str | Path) -> list[Path]:
    """Require the complete nine-plane set for the supplied BL2 layout."""
    root = Path(directory)
    files = sorted(root.glob("BL2Bfield*.txt"))
    expected = [f"BL2Bfield{plane:02d}.txt" for plane in range(9)]
    bundled = root.parent.name in {"public_demo", "private_reference"} or any(
        f.name in expected for f in files
    )
    if bundled and [f.name for f in files] != expected:
        raise ValueError("Expected all nine field files BL2Bfield00.txt through BL2Bfield08.txt.")
    if not files:
        raise FileNotFoundError(f"No magnetic field files in {root}")
    return files


def load_bfield_rows(directory: str | Path) -> tuple[np.ndarray, list[Path]]:
    directory = Path(directory)
    files = field_tables(directory)
    arrays: list[np.ndarray] = []
    for path in files:
        data = np.loadtxt(path, dtype=float)
        if data.ndim != 2 or data.shape[1] != 7:
            raise ValueError(f"{path.name}: expected seven columns x y z Bx By Bz B")
        if path.name == f"BL2Bfield{len(arrays):02d}.txt":
            if data.shape != (6800, 7) or not np.allclose(
                data[:, 1], len(arrays) / 1000, atol=1e-12, rtol=0
            ):
                raise ValueError(f"{path.name}: wrong y plane or row count")
            if not np.isfinite(data).all() or np.any(data[:, 5] <= 0):
                raise ValueError(f"{path.name}: invalid field component or axial direction")
            x = np.repeat(np.arange(-8, 9), 400) / 1000
            z = (arrays[0] if arrays else data)[:400, 2]
            if (
                not np.allclose(data[:, 0], x, atol=1e-10, rtol=0)
                or not np.allclose(data[:, 2], np.tile(z, 17), atol=1e-10, rtol=0)
                or np.any(np.diff(z) <= 0)
                or abs(z[0]) > 1e-12
                or abs(z[-1] - 0.4) > 1e-12
            ):
                raise ValueError(f"{path.name}: inconsistent field grid or row order")
            if np.any(np.abs(np.linalg.norm(data[:, 3:6], axis=1) - data[:, 6]) > 1e-5):
                raise ValueError(f"{path.name}: magnitude disagrees with the field vector")
        arrays.append(data)
    return np.vstack(arrays), files


def audit_bfield_directory(directory: str | Path) -> BFieldAudit:
    rows, files = load_bfield_rows(directory)
    nan_count = int(np.isnan(rows).sum() + np.isinf(rows).sum())
    coordinates = rows[:, :3]
    unique_coordinates = np.unique(coordinates, axis=0)
    duplicate_points = int(rows.shape[0] - unique_coordinates.shape[0])
    x = np.unique(rows[:, 0])
    y = np.unique(rows[:, 1])
    z = np.unique(rows[:, 2])
    expected = x.size * y.size * z.size
    missing = int(expected - unique_coordinates.shape[0])
    calculated_magnitude = np.linalg.norm(rows[:, 3:6], axis=1)
    residual = np.abs(calculated_magnitude - rows[:, 6])
    return BFieldAudit(
        files=len(files),
        points=int(rows.shape[0]),
        shape=(int(x.size), int(y.size), int(z.size)),
        x_range_m=(float(x.min()), float(x.max())),
        y_range_m=(float(y.min()), float(y.max())),
        z_range_m=(float(z.min()), float(z.max())),
        magnitude_range_t=(float(rows[:, 6].min()), float(rows[:, 6].max())),
        max_magnitude_residual_t=float(residual.max()),
        duplicate_points=duplicate_points,
        missing_points=missing,
        nan_count=nan_count,
    )
