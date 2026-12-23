"""Neutron-beam image processing, radial profiles, and vertex sampling."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any, BinaryIO, Literal

import numpy as np
import tifffile
from scipy import ndimage
from scipy.optimize import curve_fit, least_squares

from .models import BeamProfile

ProbabilityConvention = Literal["legacy_intensity", "area_weighted"]
IntensityTransform = Literal["raw", "square"]
CentroidMethod = Literal["weighted", "gaussian", "max_pixel"]


@dataclass(frozen=True, slots=True)
class DetectedBeamRegion:
    """One isolated beam exposure detected in a scanner montage.

    TIFF containers and TIFF image content are separate concepts. A scanner may
    store several pages, or it may place several exposures on one large page.
    The pixel bounds use NumPy's half-open convention ``x0:x1, y0:y1``.
    """

    x0_px: int
    x1_px: int
    y0_px: int
    y1_px: int
    centroid_x_px: float
    centroid_y_px: float
    peak_intensity: float
    integrated_intensity: float
    threshold_pixels: int

    @property
    def bounds(self) -> tuple[int, int, int, int]:
        return self.x0_px, self.x1_px, self.y0_px, self.y1_px

    def as_dict(self) -> dict[str, float | int]:
        return {
            "x0_px": self.x0_px,
            "x1_px": self.x1_px,
            "y0_px": self.y0_px,
            "y1_px": self.y1_px,
            "centroid_x_px": self.centroid_x_px,
            "centroid_y_px": self.centroid_y_px,
            "peak_intensity": self.peak_intensity,
            "integrated_intensity": self.integrated_intensity,
            "threshold_pixels": self.threshold_pixels,
        }


def detect_beam_regions(
    image: np.ndarray,
    *,
    maximum_regions: int = 12,
    positive_quantile: float = 0.97,
    minimum_component_pixels: int | None = None,
    padding_px: int | None = None,
) -> list[DetectedBeamRegion]:
    """Detect isolated bright exposures in a single TIFF page or montage.

    Detection is used only to offer reproducible crop choices; it never changes
    detector intensities. Connected components are formed from the brightest one
    three percent of positive, background-subtracted pixels. Each returned crop is
    padded so the radial tails and nearby background remain available for the
    user's explicit background fit.
    """
    values = np.asarray(image, dtype=float)
    if values.ndim != 2 or not np.isfinite(values).any():
        raise ValueError("beam montage must be a finite two-dimensional image")
    if maximum_regions < 1 or not 0.5 <= positive_quantile < 1.0:
        raise ValueError("invalid beam-region detection settings")
    finite = values[np.isfinite(values)]
    baseline = float(np.median(finite))
    signal = np.clip(np.where(np.isfinite(values), values - baseline, 0.0), 0.0, None)
    positive = signal[signal > 0.0]
    if positive.size < 16:
        return []
    threshold = float(np.quantile(positive, positive_quantile))
    mask = signal >= threshold
    labels, count = ndimage.label(mask)
    min_pixels = (
        max(4, int(round(values.size * 2.0e-5)))
        if minimum_component_pixels is None
        else int(minimum_component_pixels)
    )
    if min_pixels < 1:
        raise ValueError("minimum_component_pixels must be positive")
    pad = max(12, int(round(min(values.shape) * 0.03))) if padding_px is None else int(padding_px)
    if pad < 0:
        raise ValueError("padding_px cannot be negative")
    height, width = values.shape
    detected: list[DetectedBeamRegion] = []
    for label in range(1, count + 1):
        yy, xx = np.nonzero(labels == label)
        if xx.size < min_pixels:
            continue
        weights = signal[yy, xx]
        total = float(weights.sum())
        if not np.isfinite(total) or total <= 0.0:
            continue
        x0 = max(0, int(xx.min()) - pad)
        x1 = min(width, int(xx.max()) + pad + 1)
        y0 = max(0, int(yy.min()) - pad)
        y1 = min(height, int(yy.max()) + pad + 1)
        detected.append(
            DetectedBeamRegion(
                x0_px=x0,
                x1_px=x1,
                y0_px=y0,
                y1_px=y1,
                centroid_x_px=float(np.sum(xx * weights) / total),
                centroid_y_px=float(np.sum(yy * weights) / total),
                peak_intensity=float(np.max(values[yy, xx])),
                integrated_intensity=total,
                threshold_pixels=int(xx.size),
            )
        )
    # Scanner montages are most naturally read from left to right. Limit the
    # list only after ranking out weak artifacts when more components exist.
    if len(detected) > maximum_regions:
        detected = sorted(detected, key=lambda item: item.integrated_intensity, reverse=True)[
            :maximum_regions
        ]
    return sorted(detected, key=lambda item: (item.centroid_x_px, item.centroid_y_px))


def selection_to_pixel_boxes(
    selection: Mapping[str, Any] | Any,
    *,
    width: int,
    height: int,
) -> list[tuple[int, int, int, int]]:
    """Convert Streamlit/Plotly selections to half-open pixel rectangles.

    Current Streamlit emits boxes as ``{"x": [x0, x1], "y": [y0, y1]}``.
    Older Plotly integrations used separate ``x0/x1/y0/y1`` fields. Both forms,
    plus selected heatmap points, are accepted.  Every box in an event is
    returned, which lets the beam editor add BG0, BG1, ... in one operation on
    Streamlit versions that support persistent/shift box selection.
    """

    def get(obj: Mapping[str, Any] | Any, name: str, default: Any = None) -> Any:
        return obj.get(name, default) if isinstance(obj, Mapping) else getattr(obj, name, default)

    result: list[tuple[int, int, int, int]] = []
    boxes = get(selection, "box", []) or []
    for box in boxes:
        x_pair = get(box, "x")
        y_pair = get(box, "y")
        if x_pair is not None and y_pair is not None and len(x_pair) >= 2 and len(y_pair) >= 2:
            raw = (x_pair[0], x_pair[1], y_pair[0], y_pair[1])
        else:
            raw = tuple(get(box, name) for name in ("x0", "x1", "y0", "y1"))
        if all(value is not None and np.isfinite(float(value)) for value in raw):
            x_low, x_high = sorted((float(raw[0]), float(raw[1])))
            y_low, y_high = sorted((float(raw[2]), float(raw[3])))
            x0, x1 = int(np.floor(x_low)), int(np.ceil(x_high))
            y0, y1 = int(np.floor(y_low)), int(np.ceil(y_high))
            bounds = max(0, x0), min(width, x1 + 1), max(0, y0), min(height, y1 + 1)
            if bounds[0] < bounds[1] and bounds[2] < bounds[3] and bounds not in result:
                result.append(bounds)
    if result:
        return result
    points = get(selection, "points", []) or []
    xs = [get(point, "x") for point in points]
    ys = [get(point, "y") for point in points]
    xs = [float(value) for value in xs if value is not None and np.isfinite(float(value))]
    ys = [float(value) for value in ys if value is not None and np.isfinite(float(value))]
    if not xs or not ys:
        return []
    bounds = (
        max(0, int(np.floor(min(xs)))),
        min(width, int(np.ceil(max(xs))) + 1),
        max(0, int(np.floor(min(ys)))),
        min(height, int(np.ceil(max(ys))) + 1),
    )
    return [bounds] if bounds[0] < bounds[1] and bounds[2] < bounds[3] else []


def selection_to_pixel_bounds(
    selection: Mapping[str, Any] | Any,
    *,
    width: int,
    height: int,
) -> tuple[int, int, int, int] | None:
    """Return the last selected pixel rectangle for backward compatibility."""
    boxes = selection_to_pixel_boxes(selection, width=width, height=height)
    return boxes[-1] if boxes else None


def generalized_radial_model(
    radius_mm: np.ndarray | float, a: float, b: float, c_mm: float
) -> np.ndarray:
    """Legacy Historical `polynomialFun`: ``a*exp(-r**b/(2*c**2))``.

    Despite its historical name, the supplied Historical function is not a polynomial.
    It is retained here verbatim as a generalized radial-profile model so the final
    source declaration has an executable, unit-labelled Python counterpart.
    """
    radius = np.asarray(radius_mm, dtype=float)
    if c_mm <= 0:
        raise ValueError("c_mm must be positive")
    return a * np.exp(-np.power(np.clip(radius, 0.0, None), b) / (2.0 * c_mm**2))


def fit_generalized_radial_profile(profile: BeamProfile) -> tuple[np.ndarray, np.ndarray]:
    """Fit the supplied-IPF generalized radial model to a radial intensity profile.

    Returns ``(parameters, fitted_values)`` where parameters are ``[a, b, c_mm]``.
    The fit is diagnostic only; Monte Carlo sampling continues to use the measured
    profile unless the caller explicitly chooses another model.
    """
    radius = np.asarray(profile.radius_mm, dtype=float)
    intensity = np.asarray(profile.intensity, dtype=float)
    finite = np.isfinite(radius) & np.isfinite(intensity) & (radius >= 0.0)
    radius = radius[finite]
    intensity = intensity[finite]
    if radius.size < 5 or np.nanmax(intensity) <= 0:
        raise ValueError("radial profile does not contain enough positive finite data for a fit")
    positive = np.clip(intensity, 0.0, None)
    a0 = float(np.nanmax(positive))
    half_index = int(np.argmin(np.abs(positive - 0.5 * a0)))
    c0 = max(
        float(radius[half_index]),
        max(float(np.diff(radius).mean()) if radius.size > 1 else 0.1, 0.1),
    )
    params, _ = curve_fit(
        generalized_radial_model,
        radius,
        positive,
        p0=(a0, 2.0, c0),
        bounds=((0.0, 0.2, 1e-6), (np.inf, 10.0, max(float(radius.max()) * 10.0, 1.0))),
        maxfev=20_000,
    )
    fitted = generalized_radial_model(radius, *params)
    full_fit = np.interp(np.asarray(profile.radius_mm, dtype=float), radius, fitted)
    return np.asarray(params, dtype=float), full_fit


def load_tiff_frames(
    source: str | Path | BinaryIO,
) -> tuple[list[np.ndarray], list[dict[str, object]]]:
    """Load every two-dimensional image page from a TIFF container.

    Beam scanners may store one image or several pages in the same TIFF.  The
    previous loader silently selected page zero.  Returning every page makes the
    choice explicit in the application and records the exact page used.
    """
    source_name = str(source) if isinstance(source, (str, Path)) else "uploaded TIFF"
    frames: list[np.ndarray] = []
    metadata: list[dict[str, object]] = []
    with tifffile.TiffFile(source) as tif:
        for page_index, page in enumerate(tif.pages):
            array = np.asarray(page.asarray())
            if array.ndim == 2:
                page_frames = [array]
            elif array.ndim > 2 and array.shape[-1] not in {3, 4}:
                page_frames = [plane for plane in array.reshape((-1, *array.shape[-2:]))]
            else:
                raise ValueError(
                    "beam TIFF pages must be scalar two-dimensional images; "
                    f"page {page_index} has unsupported shape {array.shape}"
                )
            tags = {tag.name: tag.value for tag in page.tags.values()}
            for plane_index, plane in enumerate(page_frames):
                image = np.asarray(plane, dtype=float)
                info: dict[str, object] = {
                    "path": source_name,
                    "page_index": page_index,
                    "plane_index": plane_index,
                    "shape": image.shape,
                    "source_dtype": str(array.dtype),
                }
                info.update(tags)
                frames.append(image)
                metadata.append(info)
    if not frames:
        raise ValueError("TIFF contains no two-dimensional image pages")
    return frames, metadata


def load_tiff(path: str | Path, *, frame_index: int = 0) -> tuple[np.ndarray, dict[str, object]]:
    frames, metadata = load_tiff_frames(Path(path))
    if frame_index < 0 or frame_index >= len(frames):
        raise IndexError(f"TIFF frame {frame_index} is outside 0..{len(frames) - 1}")
    return frames[frame_index], metadata[frame_index]


def infer_pixel_size_mm(metadata: dict[str, object]) -> float:
    """Infer square-pixel size from TIFF resolution tags.

    ResolutionUnit 3 means centimetres. A tag may be stored as a rational tuple.
    """
    resolution = metadata.get("XResolution")
    y_resolution = metadata.get("YResolution")
    unit = metadata.get("ResolutionUnit")
    if resolution is None:
        raise ValueError("TIFF XResolution tag is missing")

    def ratio(value: object) -> float:
        if isinstance(value, tuple):
            return float(value[0]) / float(value[1])
        return float(value)

    pixels_per_unit = ratio(resolution)
    if not np.isfinite(pixels_per_unit) or pixels_per_unit <= 0.0:
        raise ValueError("TIFF XResolution must be positive and finite")
    if y_resolution is not None:
        y_pixels_per_unit = ratio(y_resolution)
        if not np.isclose(y_pixels_per_unit, pixels_per_unit, rtol=1e-6, atol=0.0):
            raise ValueError("TIFF has non-square pixels; separate x/y calibration is required")
    unit_value = int(unit) if unit is not None else 1
    if unit_value == 3:  # centimetre
        return 10.0 / pixels_per_unit
    if unit_value == 2:  # inch
        return 25.4 / pixels_per_unit
    raise ValueError("TIFF resolution unit is unspecified; provide pixel_size_mm explicitly")


def transform_intensity(image: np.ndarray, transform: IntensityTransform = "raw") -> np.ndarray:
    """Apply an explicitly declared detector-intensity calibration.

    ``raw`` uses the TIFF/array values exactly as stored and is required for an
    already-linear intensity or PSL array. ``square`` implements the recovered
    raw-scanner conversion ``PSL = RawColor**2``. It is never applied implicitly,
    because applying it twice would distort the radial source distribution.
    """
    values = np.asarray(image, dtype=float)
    if transform == "raw":
        return values.copy()
    if transform == "square":
        return np.square(values)
    raise ValueError(f"unknown intensity transform: {transform}")


def gaussian_centroid(image: np.ndarray) -> tuple[float, float]:
    """Robust elliptical-Gaussian centroid with a planar background."""
    data = np.asarray(image, dtype=float)
    if data.ndim != 2:
        raise ValueError("image must be two-dimensional")
    y, x = np.indices(data.shape, dtype=float)
    positive = np.clip(data, 0.0, None)
    total = float(positive.sum())
    if total <= 0:
        raise ValueError("image has no positive signal")
    x0 = float((x * positive).sum() / total)
    y0 = float((y * positive).sum() / total)
    sx = max(float(np.sqrt(((x - x0) ** 2 * positive).sum() / total)), 1.0)
    sy = max(float(np.sqrt(((y - y0) ** 2 * positive).sum() / total)), 1.0)
    amplitude = max(float(np.percentile(data, 99.5) - np.median(data)), 1.0)

    def residual(parameters: np.ndarray) -> np.ndarray:
        a, cx, cy, wx, wy, b0, bx, by = parameters
        model = (
            b0
            + bx * (x - cx)
            + by * (y - cy)
            + a * np.exp(-0.5 * (((x - cx) / wx) ** 2 + ((y - cy) / wy) ** 2))
        )
        return (model - data).ravel()

    initial = np.array([amplitude, x0, y0, sx, sy, float(np.median(data)), 0.0, 0.0])
    lower = np.array([0.0, 0.0, 0.0, 0.5, 0.5, -np.inf, -np.inf, -np.inf])
    upper = np.array(
        [
            np.inf,
            data.shape[1] - 1.0,
            data.shape[0] - 1.0,
            data.shape[1],
            data.shape[0],
            np.inf,
            np.inf,
            np.inf,
        ]
    )
    fit = least_squares(residual, initial, bounds=(lower, upper), loss="soft_l1", max_nfev=100)
    return float(fit.x[1]), float(fit.x[2])


def max_pixel_centroid(image: np.ndarray) -> tuple[float, float]:
    """Return the brightest pixel as `(x, y)`, matching Historical `ImageStats`."""
    values = np.asarray(image, dtype=float)
    if values.ndim != 2 or not np.isfinite(values).any():
        raise ValueError("image must be a finite two-dimensional array")
    row, column = np.unravel_index(int(np.nanargmax(values)), values.shape)
    return float(column), float(row)


def choose_centroid(image: np.ndarray, method: CentroidMethod) -> tuple[float, float]:
    if method == "weighted":
        return weighted_centroid(image)
    if method == "gaussian":
        return gaussian_centroid(image)
    if method == "max_pixel":
        return max_pixel_centroid(image)
    raise ValueError(f"unknown centroid method: {method}")


def _threshold_crossing_width(profile: np.ndarray, pixel_size_mm: float, fraction: float) -> float:
    values = np.asarray(profile, dtype=float)
    if values.ndim != 1 or values.size < 3:
        raise ValueError("profile must be a one-dimensional array with at least three points")
    if (
        not np.all(np.isfinite(values))
        or values.max() <= 0
        or not (0 < fraction < 1)
        or not np.isfinite(pixel_size_mm)
        or pixel_size_mm <= 0
    ):
        raise ValueError("Check the image, pixel scale and fractional height")
    peak = int(np.argmax(values))
    threshold = fraction * float(values[peak])
    left = peak
    while left > 0 and values[left] >= threshold:
        left -= 1
    if left == 0 and values[left] >= threshold:
        left_position = 0.0
    else:
        delta = values[left + 1] - values[left]
        left_position = left + (threshold - values[left]) / delta if delta else float(left)
    right = peak
    while right < values.size - 1 and values[right] >= threshold:
        right += 1
    if right == values.size - 1 and values[right] >= threshold:
        right_position = float(values.size - 1)
    else:
        delta = values[right] - values[right - 1]
        right_position = (
            (right - 1) + (threshold - values[right - 1]) / delta if delta else float(right)
        )
    return float((right_position - left_position) * pixel_size_mm)


def analyze_beam_image(
    path: str | Path,
    *,
    crop_center_xy: tuple[float, float],
    crop_half_width_px: int,
    pixel_size_mm: float,
    intensity_transform: IntensityTransform = "raw",
    frame_index: int = 0,
    probability_convention: ProbabilityConvention = "legacy_intensity",
) -> tuple[BeamProfile, dict[str, object], np.ndarray]:
    """Run a reproducible TIFF-to-beam-profile analysis.

    The returned dictionary records the crop, background, fitted centroid, and
    5%-of-peak horizontal/vertical diameter estimates.
    """
    raw, metadata = load_tiff(path, frame_index=frame_index)
    cx, cy = crop_center_xy
    x0 = int(round(cx)) - crop_half_width_px
    x1 = int(round(cx)) + crop_half_width_px
    y0 = int(round(cy)) - crop_half_width_px
    y1 = int(round(cy)) + crop_half_width_px
    if x0 < 0 or y0 < 0 or x1 > raw.shape[1] or y1 > raw.shape[0]:
        raise ValueError("beam-image crop lies outside the TIFF")
    transformed = transform_intensity(raw[y0:y1, x0:x1], intensity_transform)
    background = estimate_background(transformed)
    corrected = transformed - background
    centroid = gaussian_centroid(corrected)
    horizontal = _threshold_crossing_width(corrected.sum(axis=0), pixel_size_mm, 0.05)
    vertical = _threshold_crossing_width(corrected.sum(axis=1), pixel_size_mm, 0.05)
    profile = radial_profile(
        corrected,
        pixel_size_mm=pixel_size_mm,
        background=0.0,
        centroid=centroid,
        clip_negative=False,
        probability_convention=probability_convention,
        source=str(path),
    )
    analysis = {
        **metadata,
        "crop_center_x_px": float(cx),
        "crop_center_y_px": float(cy),
        "crop_half_width_px": int(crop_half_width_px),
        "tiff_frame_index": int(frame_index),
        "intensity_transform": intensity_transform,
        "background": float(background),
        "centroid_x_roi_px": float(centroid[0]),
        "centroid_y_roi_px": float(centroid[1]),
        "horizontal_diameter_mm": horizontal,
        "vertical_diameter_mm": vertical,
        "mean_diameter_mm": 0.5 * (horizontal + vertical),
        "probability_convention": probability_convention,
    }
    return profile, analysis, corrected


def estimate_background(image: np.ndarray, border_pixels: int = 10) -> float:
    image = np.asarray(image, dtype=float)
    if image.ndim != 2:
        raise ValueError("image must be two-dimensional")
    b = max(1, min(border_pixels, min(image.shape) // 4))
    border = np.concatenate(
        (image[:b, :].ravel(), image[-b:, :].ravel(), image[:, :b].ravel(), image[:, -b:].ravel())
    )
    return float(np.median(border))


def roi_background(
    image: np.ndarray,
    rectangles: list[tuple[int, int, int, int]],
    *,
    statistic: Literal["mean", "median"] = "mean",
) -> float:
    """Estimate background from one or more rectangular ROIs.

    Coordinates are pixel indices ``(x0, x1, y0, y1)`` with the high edge
    excluded, matching ordinary NumPy slicing.  The original Historical workflow lets
    the user draw multiple background regions before saving a background wave;
    this helper makes that selection explicit, reproducible, and testable.
    """
    values = np.asarray(image, dtype=float)
    if values.ndim != 2:
        raise ValueError("image must be two-dimensional")
    if not rectangles:
        raise ValueError("at least one background rectangle is required")
    # Overlapping rectangles select each pixel only once.
    selected = values[roi_mask(values.shape, rectangles) & np.isfinite(values)]
    if not selected.size:
        raise ValueError("selected background ROIs contain no finite pixels")
    if statistic == "mean":
        return float(np.mean(selected))
    if statistic == "median":
        return float(np.median(selected))
    raise ValueError(f"unknown ROI background statistic: {statistic}")


def roi_mask(
    image_shape: tuple[int, int], rectangles: list[tuple[int, int, int, int]]
) -> np.ndarray:
    """Return a Boolean mask for selected rectangular background regions."""
    height, width = image_shape
    mask = np.zeros((height, width), dtype=bool)
    for rectangle in rectangles:
        if len(rectangle) != 4 or not all(np.isfinite(v) and int(v) == v for v in rectangle):
            raise ValueError("Each ROI requires four integer bounds.")
        x0, x1, y0, y1 = (int(v) for v in rectangle)
        if x0 < 0 or y0 < 0 or x1 > width or y1 > height or x1 <= x0 or y1 <= y0:
            raise ValueError(f"background ROI {rectangle!r} lies outside image shape {image_shape}")
        mask[y0:y1, x0:x1] = True
    return mask


def remove_planar_background(
    image: np.ndarray,
    rectangles: list[tuple[int, int, int, int]],
    *,
    clip_negative: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fit and subtract an order-1 background plane from selected ROI pixels.

    This reproduces the mathematical operation invoked by the supplied Historical line
    ``ImageRemoveBackground/R=M_ROIMask /W/P=1 beamImageWv``: a first-order
    polynomial ``c0 + cx*x + cy*y`` is fitted using only the ROI pixels and then
    subtracted over the whole image.  Pixel indices are used as coordinates.

    Returns ``(corrected, fitted_background, coefficients)`` where coefficients are
    ``[c0, cx, cy]``.
    """
    values = np.asarray(image, dtype=float)
    if values.ndim != 2:
        raise ValueError("image must be two-dimensional")
    mask = roi_mask(values.shape, rectangles)
    yy, xx = np.indices(values.shape, dtype=float)
    selected = mask & np.isfinite(values)
    if np.count_nonzero(selected) < 3:
        raise ValueError("at least three finite ROI pixels are required for a planar fit")
    design = np.column_stack((np.ones(np.count_nonzero(selected)), xx[selected], yy[selected]))
    coefficients, _, rank, _ = np.linalg.lstsq(design, values[selected], rcond=None)
    if rank < 3:
        raise ValueError("The background pixels must span both image axes.")
    fitted = coefficients[0] + coefficients[1] * xx + coefficients[2] * yy
    corrected = values - fitted
    if clip_negative:
        corrected = np.clip(corrected, 0.0, None)
    return corrected, fitted, coefficients


def subtract_background(image: np.ndarray, background: float) -> np.ndarray:
    return np.clip(np.asarray(image, dtype=float) - float(background), 0.0, None)


def weighted_centroid(image: np.ndarray) -> tuple[float, float]:
    weights = np.asarray(image, dtype=float)
    if weights.ndim != 2:
        raise ValueError("image must be two-dimensional")
    total = float(weights.sum())
    if not np.isfinite(total) or total <= 0:
        raise ValueError("image has no positive finite weight")
    yy, xx = np.indices(weights.shape, dtype=float)
    return float((xx * weights).sum() / total), float((yy * weights).sum() / total)


def crop_centered(
    image: np.ndarray, center_x_px: float, center_y_px: float, size_px: int
) -> np.ndarray:
    if size_px <= 0:
        raise ValueError("size_px must be positive")
    x0 = int(round(center_x_px - size_px / 2))
    y0 = int(round(center_y_px - size_px / 2))
    x1, y1 = x0 + size_px, y0 + size_px
    if x0 < 0 or y0 < 0 or x1 > image.shape[1] or y1 > image.shape[0]:
        raise ValueError("requested crop extends outside the image")
    return np.asarray(image[y0:y1, x0:x1]).copy()


def _continuous_cdf(radius, pdf):
    area = np.diff(radius) * (pdf[:-1] + pdf[1:]) * 0.5
    cdf = np.r_[0.0, np.cumsum(area)]
    if not np.isfinite(cdf[-1]) or cdf[-1] <= 0:
        raise ValueError("No finite probability inside the radial range")
    return cdf / cdf[-1]


def radial_profile(
    image: np.ndarray,
    *,
    pixel_size_mm: float,
    background: float | None = None,
    centroid: tuple[float, float] | None = None,
    centroid_method: CentroidMethod = "weighted",
    bin_width_px: float = 1.0,
    radial_bin_width_mm: float | None = None,
    probability_convention: ProbabilityConvention = "legacy_intensity",
    source: str = "",
    clip_negative: bool = False,
) -> BeamProfile:
    """Construct an azimuthally averaged radial profile.

    Pixel intensity is split linearly between the two nearest radial bins, mirroring
    the procedure described in the dissertation. `legacy_intensity` normalizes the
    radial mean intensity directly. `area_weighted` multiplies by annular area before
    normalization and is the mathematically appropriate radial PDF for sampling a
    two-dimensional axisymmetric intensity distribution. Both are retained so the
    historical workflow can be compared without silently changing its convention.
    """
    if pixel_size_mm <= 0 or bin_width_px <= 0:
        raise ValueError("pixel_size_mm and bin_width_px must be positive")
    raw = np.asarray(image, dtype=float)
    if raw.ndim != 2 or raw.size == 0 or not np.isfinite(raw).all():
        raise ValueError("Expected a finite, nonempty 2D image")
    bg = estimate_background(raw) if background is None else float(background)
    if not np.isfinite([bg, bin_width_px, pixel_size_mm]).all():
        raise ValueError("Background and pixel scales must be finite")
    signal = subtract_background(raw, bg) if clip_negative else (raw - bg)
    cx, cy = choose_centroid(signal, centroid_method) if centroid is None else centroid
    if not (0 <= cx < raw.shape[1] and 0 <= cy < raw.shape[0]):
        raise ValueError("The beam center lies outside the image")
    yy, xx = np.indices(signal.shape, dtype=float)
    radius_px = np.hypot(xx - cx, yy - cy) / bin_width_px
    lower = np.floor(radius_px).astype(int)
    fraction = radius_px - lower
    upper = lower + 1
    n_bins = int(upper.max()) + 1

    weighted_sum = np.zeros(n_bins, dtype=float)
    weight = np.zeros(n_bins, dtype=float)
    values = signal.ravel()
    lo = lower.ravel()
    hi = upper.ravel()
    frac = fraction.ravel()
    np.add.at(weighted_sum, lo, values * (1.0 - frac))
    np.add.at(weight, lo, 1.0 - frac)
    np.add.at(weighted_sum, hi, values * frac)
    np.add.at(weight, hi, frac)
    mean_intensity = np.divide(
        weighted_sum, weight, out=np.zeros_like(weighted_sum), where=weight > 0
    )
    radial_step_mm = (
        bin_width_px * pixel_size_mm if radial_bin_width_mm is None else float(radial_bin_width_mm)
    )
    if radial_step_mm <= 0:
        raise ValueError("radial_bin_width_mm must be positive")
    radius_mm = np.arange(n_bins, dtype=float) * radial_step_mm

    if probability_convention == "legacy_intensity":
        probability_mass = np.clip(mean_intensity, 0.0, None)
    elif probability_convention == "area_weighted":
        dr = radial_step_mm
        inner = np.maximum(radius_mm - 0.5 * dr, 0.0)
        outer = radius_mm + 0.5 * dr
        annular_area = np.pi * (outer * outer - inner * inner)
        probability_mass = np.clip(mean_intensity, 0.0, None) * annular_area
    else:
        raise ValueError(f"unknown probability convention: {probability_convention}")

    total = float(probability_mass.sum())
    if total <= 0:
        raise ValueError("radial profile has zero probability mass")
    pdf = probability_mass / total
    cdf = _continuous_cdf(radius_mm, pdf)
    return BeamProfile(
        radius_mm=radius_mm,
        intensity=mean_intensity,
        radial_pdf=pdf,
        radial_cdf=cdf,
        centroid_x_px=float(cx),
        centroid_y_px=float(cy),
        pixel_size_mm=float(pixel_size_mm),
        background=bg,
        probability_convention=probability_convention,
        source=source,
    )


def source_historical_radial_profile(
    image: np.ndarray,
    *,
    background: float = 0.0,
    source: str = "",
) -> BeamProfile:
    """Reproduce the supplied IPF radial-center and radius-axis conventions.

    The procedure uses the maximum-intensity pixel and assigns 0.0001 m
    (0.1 mm) per radial bin even though the displayed image scale is 0.2 mm/px.
    This function exists for source comparison; `radial_profile` with the image
    calibration is the validated scientific default.
    """
    return radial_profile(
        image,
        pixel_size_mm=0.2,
        background=background,
        centroid_method="max_pixel",
        radial_bin_width_mm=0.1,
        probability_convention="legacy_intensity",
        source=source,
        clip_negative=False,
    )


def restrict_profile(profile: BeamProfile, limit_mm: float = 0.0) -> BeamProfile:
    """Limit the source at the image plane. Zero preserves the full distribution.

    Account for lost probability using the piecewise linear density actually
    sampled by rejection. Interpolate the last ordinate for a cut between nodes.
    """
    if not np.isfinite(limit_mm) or limit_mm < 0:
        raise ValueError("The source radius limit must be nonnegative and finite")
    x = profile.radius_mm
    if limit_mm == 0 or limit_mm >= x[-1]:
        return profile
    r = np.append(x[x < limit_mm], limit_mm)
    y = np.interp(r, x, profile.radial_pdf)

    def mass(grid, values):
        return float(np.sum(np.diff(grid) * (values[:-1] + values[1:]) * 0.5))

    integral = mass(r, y)
    if integral <= 0:
        raise ValueError("The radius limit excludes the entire beam")
    keep = min(1.0, integral / mass(x, profile.radial_pdf))
    pdf = y / y.sum()
    cdf = _continuous_cdf(r, pdf)
    return replace(
        profile,
        radius_mm=r,
        intensity=np.interp(r, x, profile.intensity),
        radial_pdf=pdf,
        radial_cdf=cdf,
        excluded_probability=1 - keep * (1 - profile.excluded_probability),
    )


def sample_radius(profile: BeamProfile, size: int, rng: np.random.Generator) -> np.ndarray:
    """Invert the integral of the same linear density as rejection sampling."""
    if size < 0:
        raise ValueError("size must be non-negative")
    x, y = profile.radius_mm, profile.radial_pdf
    dx = np.diff(x)
    c = np.r_[0.0, np.cumsum(dx * (y[1:] + y[:-1]) / 2)]
    if not np.isfinite(c[-1]) or c[-1] <= 0 or np.any(dx <= 0) or np.any(y < 0):
        raise ValueError("Invalid radial density")
    u = rng.random(size) * c[-1]
    i = np.minimum(np.searchsorted(c, u, side="right") - 1, len(dx) - 1)
    area = u - c[i]
    slope = (y[i + 1] - y[i]) / dx[i]
    denom = y[i] + np.sqrt(np.maximum(y[i] ** 2 + 2 * slope * area, 0))
    return x[i] + np.divide(2 * area, denom, out=np.zeros_like(area), where=denom > 0)


def sample_radius_rejection(
    profile: BeamProfile,
    size: int,
    rng: np.random.Generator,
    *,
    batch_size: int = 4096,
) -> np.ndarray:
    """Sample radius using the continuous acceptance-rejection method in the IPF.

    The supplied Historical function chooses ``x`` uniformly between the minimum and
    maximum radius, chooses ``u`` uniformly between zero and the maximum radial
    intensity, and accepts when ``u < interp(x, radiusWave, reltv_Intensty)``.
    This routine implements that algorithm with vectorized proposal batches.
    """
    if size < 0 or batch_size <= 0:
        raise ValueError("size must be non-negative and batch_size positive")
    if size == 0:
        return np.empty(0, dtype=float)
    radius = np.asarray(profile.radius_mm, dtype=float)
    intensity = np.asarray(
        profile.radial_pdf,
        dtype=float,
    )
    if not np.isfinite(radius).all() or not np.isfinite(intensity).all():
        raise ValueError("Beam profile must be finite")
    if radius.ndim != 1 or intensity.shape != radius.shape or radius.size < 2:
        raise ValueError("beam profile radius/intensity arrays are invalid")
    if np.any(np.diff(radius) <= 0):
        raise ValueError("beam-profile radius must be strictly increasing")
    ymax = float(np.nanmax(intensity))
    if not np.isfinite(ymax) or ymax <= 0:
        raise ValueError("beam profile has no positive intensity for rejection sampling")
    result = np.empty(size, dtype=float)
    filled = 0
    attempts = 0
    max_attempts = max(100_000, size * 10_000)
    while filled < size:
        count = min(batch_size, max(batch_size // 4, (size - filled) * 3))
        x = rng.uniform(float(radius[0]), float(radius[-1]), count)
        u = rng.uniform(0.0, ymax, count)
        y = np.interp(x, radius, intensity)
        accepted = x[u < y]
        take = min(accepted.size, size - filled)
        if take:
            result[filled : filled + take] = accepted[:take]
            filled += take
        attempts += count
        if attempts > max_attempts and filled < size:
            raise RuntimeError("beam rejection sampler did not converge; inspect radial intensity")
    return result


def sample_xy(
    profile: BeamProfile, size: int, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray]:
    radius = sample_radius(profile, size, rng)
    phi = rng.uniform(0.0, 2.0 * np.pi, size=size)
    return radius * np.cos(phi), radius * np.sin(phi)


def scale_radius_for_divergence(
    initial_radius_mm: np.ndarray,
    z_mm: np.ndarray,
    *,
    upstream_radius_mm: float,
    divergence_angle_rad: float,
    upstream_z_mm: float = 400.0,
) -> np.ndarray:
    if not (0 <= divergence_angle_rad < np.pi / 2):
        raise ValueError("Divergence must be in [0, pi/2) radians")
    if not np.isfinite(upstream_radius_mm) or upstream_radius_mm <= 0:
        raise ValueError("upstream_radius_mm must be positive")
    axial_distance = upstream_z_mm - np.asarray(z_mm, dtype=float)
    scale = 1.0 + axial_distance * np.tan(divergence_angle_rad) / upstream_radius_mm
    if np.any(~np.isfinite(scale)) or np.any(scale <= 0):
        raise ValueError("Check the beam reference plane and axial range")
    return np.asarray(initial_radius_mm, dtype=float) * scale


def divergence_angle(
    upstream_radius_mm: float,
    downstream_radius_mm: float,
    separation_mm: float,
    *,
    small_angle: bool = False,
) -> float:
    """Geometric half-angle in radians. Select small_angle for Eq. 5.15."""
    values = (upstream_radius_mm, downstream_radius_mm, separation_mm)
    if not np.all(np.isfinite(values)) or min(values) <= 0:
        raise ValueError("Both radii and their separation must be finite and positive")
    change = downstream_radius_mm - upstream_radius_mm
    return float(change / separation_mm if small_angle else np.arctan2(change, separation_mm))


def threshold_diameter_mm(
    image: np.ndarray,
    *,
    pixel_size_mm: float,
    centroid: tuple[float, float] | None = None,
    centroid_method: CentroidMethod = "weighted",
    background: float | None = None,
    fraction_of_peak: float = 0.05,
) -> tuple[float, float, float]:
    """Estimate horizontal, vertical, and mean diameters at a fraction of peak."""
    if not 0.0 < fraction_of_peak < 1.0:
        raise ValueError("fraction_of_peak must lie between zero and one")
    bg = estimate_background(image) if background is None else float(background)
    signal = subtract_background(image, bg)
    cx, cy = choose_centroid(signal, centroid_method) if centroid is None else centroid
    row = signal[int(round(cy)), :]
    column = signal[:, int(round(cx))]

    horizontal = _threshold_crossing_width(row, pixel_size_mm, fraction_of_peak)
    vertical = _threshold_crossing_width(column, pixel_size_mm, fraction_of_peak)
    return horizontal, vertical, 0.5 * (horizontal + vertical)


def profile_metadata(profile: BeamProfile) -> dict[str, object]:
    result = asdict(profile)
    for key in ("radius_mm", "intensity", "radial_pdf", "radial_cdf"):
        result[key] = f"array(shape={getattr(profile, key).shape})"
    return result
