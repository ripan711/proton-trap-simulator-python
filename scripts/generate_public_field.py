"""Generate the deterministic, explicitly synthetic magnetic field for the public demo.

The model is an axisymmetric, current-free paraxial expansion around a smooth
artificial on-axis solenoidal profile. It is deliberately not fitted to, derived
from, or presented as BL2 calculation data.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "data" / "public_demo" / "bfield"


def main() -> None:
    x_m = np.arange(-8, 9) * 0.001
    y_m = np.arange(9) * 0.001
    z_m = np.linspace(0, 0.4, 400)

    # Smooth artificial solenoid plateau, chosen only to exercise interpolation,
    # transverse components, magnetic mirrors, and trajectory plots.
    window = 0.5 * (np.tanh((z_m - 0.021) / 0.018) - np.tanh((z_m - 0.440) / 0.050))
    b0_t = 3.10 + 1.48 * window
    first = np.gradient(b0_t, z_m, edge_order=2)
    second = np.gradient(first, z_m, edge_order=2)
    third = np.gradient(second, z_m, edge_order=2)

    xx, yy, zz = np.meshgrid(x_m, y_m, z_m, indexing="ij")
    rr = np.hypot(xx, yy)
    b0 = np.broadcast_to(b0_t, xx.shape)
    d1 = np.broadcast_to(first, xx.shape)
    d2 = np.broadcast_to(second, xx.shape)
    d3 = np.broadcast_to(third, xx.shape)
    br = -0.5 * rr * d1 + (rr**3 / 16.0) * d3
    radial_scale = np.divide(br, rr, out=np.zeros_like(br), where=rr > 0.0)
    bx = radial_scale * xx
    by = radial_scale * yy
    bz = b0 - 0.25 * rr**2 * d2
    magnitude = np.sqrt(bx**2 + by**2 + bz**2)

    rows = np.column_stack(
        (xx.ravel(), yy.ravel(), zz.ravel(), bx.ravel(), by.ravel(), bz.ravel(), magnitude.ravel())
    )
    OUTPUT.mkdir(parents=True, exist_ok=True)
    # Each y plane is a separate table. Within each x block, z changes fastest.
    grid = rows.reshape(x_m.size, y_m.size, z_m.size, 7)
    for index in range(y_m.size):
        table = grid[:, index].reshape(-1, 7)
        np.savetxt(OUTPUT / f"BL2Bfield{index:02d}.txt", table, fmt="%.14g")
    print(f"Wrote {y_m.size} field planes to {OUTPUT}")


if __name__ == "__main__":
    main()
