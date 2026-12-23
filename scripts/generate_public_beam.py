"""Generate the deterministic, non-experimental beam image used by the public demo."""

from __future__ import annotations

from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "data" / "public_demo" / "synthetic_beam.npy"


def main() -> None:
    size = 120
    yy, xx = np.indices((size, size), dtype=float)
    center_x, center_y = 60.0, 60.0
    dx = xx - center_x
    dy = yy - center_y
    radius_px = np.hypot(dx, dy)
    # A round core and a faint shoulder taper smoothly to zero at 5 mm.
    core = 48_000.0 * np.exp(-0.5 * (radius_px / 8.5) ** 2)
    shoulder = 3_000.0 * np.exp(-0.5 * (radius_px / 15.0) ** 2)
    edge = np.clip((radius_px - 18.0) / 7.0, 0.0, 1.0)
    signal = (core + shoulder) * 0.5 * (1 + np.cos(np.pi * edge))
    background = 135.0 + 0.18 * xx - 0.11 * yy
    image = signal + background
    image = image[10:111, 10:111]
    np.save(OUTPUT, image.astype(np.float64))
    print(f"Wrote {OUTPUT} with shape {image.shape}")


if __name__ == "__main__":
    main()
