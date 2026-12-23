from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from bl2_trap.beam import divergence_angle, radial_profile, sample_radius, weighted_centroid

ROOT = Path(__file__).resolve().parents[1]


def test_synthetic_centroid_and_probability_normalization() -> None:
    image = np.load(ROOT / "data" / "public_demo" / "synthetic_beam.npy")
    background = float(np.median(image[:10]))
    signal = np.clip(image - background, 0, None)
    cx, cy = weighted_centroid(signal)
    assert cx == pytest.approx(50.0, abs=0.7)
    assert cy == pytest.approx(50.0, abs=0.7)
    profile = radial_profile(image, pixel_size_mm=0.2, background=background)
    assert profile.radial_pdf.sum() == pytest.approx(1.0)
    assert profile.radial_cdf[-1] == pytest.approx(1.0)
    samples = sample_radius(profile, 20_000, np.random.default_rng(711))
    assert np.all(samples >= 0)
    assert np.quantile(samples, 0.99) < 6.0


def test_area_weighting_changes_radial_sampling_as_expected() -> None:
    image = np.ones((101, 101), dtype=float)
    legacy = radial_profile(
        image, pixel_size_mm=1.0, background=0.0, probability_convention="legacy_intensity"
    )
    area = radial_profile(
        image, pixel_size_mm=1.0, background=0.0, probability_convention="area_weighted"
    )
    legacy_mean = float(np.sum(legacy.radius_mm * legacy.radial_pdf))
    area_mean = float(np.sum(area.radius_mm * area.radial_pdf))
    assert area_mean > legacy_mean


def test_divergence_matches_thesis_input_values() -> None:
    assert divergence_angle(3.31, 6.93, 1700.0, small_angle=True) == pytest.approx(0.0021294117647)


def test_optional_detector_intensity_transform_is_explicit() -> None:
    from bl2_trap.beam import transform_intensity

    image = np.asarray([[0.0, 2.0], [3.0, 4.0]])
    assert np.array_equal(transform_intensity(image, "raw"), image)
    assert np.array_equal(transform_intensity(image, "square"), image**2)


def test_multi_page_tiff_exposes_every_image(tmp_path: Path) -> None:
    import tifffile

    from bl2_trap.beam import load_tiff_frames

    first = np.arange(30, dtype=np.uint16).reshape(5, 6)
    second = np.arange(42, dtype=np.uint16).reshape(6, 7)
    path = tmp_path / "beam_pages.tif"
    with tifffile.TiffWriter(path) as writer:
        writer.write(first)
        writer.write(second)
    frames, metadata = load_tiff_frames(path)
    assert len(frames) == 2
    assert np.array_equal(frames[0], first)
    assert np.array_equal(frames[1], second)
    assert metadata[0]["page_index"] == 0
    assert metadata[1]["page_index"] == 1


def test_single_page_montage_detects_each_beam_exposure() -> None:
    from bl2_trap.beam import detect_beam_regions

    yy, xx = np.indices((240, 520), dtype=float)
    image = np.zeros((240, 520), dtype=float)
    for amplitude, cx, cy in (
        (6000.0, 60.0, 130.0),
        (10000.0, 180.0, 115.0),
        (30000.0, 320.0, 120.0),
        (62000.0, 455.0, 118.0),
    ):
        image += amplitude * np.exp(-0.5 * (((xx - cx) / 7.0) ** 2 + ((yy - cy) / 8.0) ** 2))
    regions = detect_beam_regions(image, minimum_component_pixels=10, padding_px=20)
    assert len(regions) == 4
    assert [region.centroid_x_px for region in regions] == pytest.approx(
        [60.0, 180.0, 320.0, 455.0], abs=0.5
    )
    for region in regions:
        assert region.x0_px < region.centroid_x_px < region.x1_px
        assert region.y0_px < region.centroid_y_px < region.y1_px


def test_streamlit_box_selection_schema_maps_to_pixel_bounds() -> None:
    from bl2_trap.beam import selection_to_pixel_bounds, selection_to_pixel_boxes

    current_schema = {"box": [{"x": [10.2, 24.8], "y": [31.7, 15.1]}], "points": []}
    assert selection_to_pixel_bounds(current_schema, width=100, height=80) == (10, 26, 15, 33)
    legacy_schema = {"box": [{"x0": 4, "x1": 8, "y0": 6, "y1": 12}], "points": []}
    assert selection_to_pixel_bounds(legacy_schema, width=100, height=80) == (4, 9, 6, 13)
    multiple = {
        "box": [
            {"x": [2.1, 8.6], "y": [3.2, 7.1]},
            {"x0": 20, "x1": 29, "y0": 30, "y1": 39},
        ],
        "points": [],
    }
    assert selection_to_pixel_boxes(multiple, width=100, height=80) == [
        (2, 10, 3, 9),
        (20, 30, 30, 40),
    ]
    assert selection_to_pixel_bounds(multiple, width=100, height=80) == (20, 30, 30, 40)


def test_tiff_resolution_is_converted_to_millimetres_per_pixel() -> None:
    from bl2_trap.beam import infer_pixel_size_mm

    assert infer_pixel_size_mm({"XResolution": (10000, 200), "ResolutionUnit": 3}) == pytest.approx(
        0.2
    )
    assert infer_pixel_size_mm({"XResolution": (300, 1), "ResolutionUnit": 2}) == pytest.approx(
        25.4 / 300.0
    )
    with pytest.raises(ValueError, match="unspecified"):
        infer_pixel_size_mm({"XResolution": (72, 1), "ResolutionUnit": 1})


def test_default_profile_convention_is_thesis_legacy() -> None:
    image = np.ones((31, 31), dtype=float)
    profile = radial_profile(image, pixel_size_mm=1.0, background=0.0)
    assert profile.probability_convention == "legacy_intensity"


def test_tiff_analysis_pipeline_records_crop_and_normalizes(tmp_path: Path) -> None:
    import tifffile

    from bl2_trap.beam import analyze_beam_image

    yy, xx = np.indices((80, 90), dtype=float)
    image = 2.0 + 40.0 * np.exp(-((xx - 45.0) ** 2 + (yy - 40.0) ** 2) / (2.0 * 5.0**2))
    path = tmp_path / "beam.tif"
    tifffile.imwrite(path, image.astype(np.float32))
    profile, analysis, corrected = analyze_beam_image(
        path,
        crop_center_xy=(45.0, 40.0),
        crop_half_width_px=25,
        pixel_size_mm=0.2,
        intensity_transform="raw",
    )
    assert corrected.shape == (50, 50)
    assert analysis["crop_center_x_px"] == 45.0
    assert analysis["mean_diameter_mm"] > 0.0
    assert profile.radial_pdf.sum() == pytest.approx(1.0)


def test_roi_background_and_mask():
    from bl2_trap.beam import roi_background, roi_mask

    image = np.arange(100, dtype=float).reshape(10, 10)
    rectangles = [(0, 2, 0, 2), (8, 10, 8, 10)]
    selected = np.concatenate([image[0:2, 0:2].ravel(), image[8:10, 8:10].ravel()])
    assert roi_background(image, rectangles, statistic="mean") == pytest.approx(
        float(selected.mean())
    )
    assert roi_background(image, rectangles, statistic="median") == pytest.approx(
        float(np.median(selected))
    )
    mask = roi_mask(image.shape, rectangles)
    assert mask.sum() == 8
    assert mask[0, 0] and mask[9, 9] and not mask[5, 5]


def test_remove_planar_background_reproduces_linear_surface():
    from bl2_trap.beam import remove_planar_background

    yy, xx = np.indices((20, 30), dtype=float)
    plane = 7.0 + 0.4 * xx - 0.25 * yy
    signal = np.zeros_like(plane)
    signal[7:13, 10:20] = 50.0
    image = plane + signal
    rois = [(0, 8, 0, 20), (22, 30, 0, 20)]
    corrected, fitted, coefficients = remove_planar_background(image, rois)
    assert coefficients == pytest.approx([7.0, 0.4, -0.25], abs=1e-10)
    assert fitted == pytest.approx(plane, abs=1e-10)
    assert corrected[9, 15] == pytest.approx(50.0, abs=1e-10)
    assert corrected[2, 2] == pytest.approx(0.0, abs=1e-10)


def test_source_rejection_radius_sampler_follows_positive_profile():
    from bl2_trap.beam import sample_radius_rejection
    from bl2_trap.models import BeamProfile

    r = np.linspace(0.0, 4.0, 41)
    intensity = np.maximum(1.0 - r / 4.0, 0.0)
    pdf = intensity / intensity.sum()
    profile = BeamProfile(r, intensity, pdf, np.cumsum(pdf), 0.0, 0.0, 0.1, 0.0, "legacy_intensity")
    rng = np.random.default_rng(4)
    sampled = sample_radius_rejection(profile, 5000, rng)
    assert np.all((sampled >= 0.0) & (sampled <= 4.0))
    # Density falls with r, so the accepted mean is well below the midpoint.
    assert sampled.mean() < 1.6


def test_generalized_radial_fit_matches_supplied_historical_function_form():
    from bl2_trap.beam import fit_generalized_radial_profile, generalized_radial_model
    from bl2_trap.models import BeamProfile

    radius = np.linspace(0.0, 6.0, 121)
    intensity = generalized_radial_model(radius, 12.0, 2.0, 2.2)
    pdf = intensity / intensity.sum()
    profile = BeamProfile(
        radius,
        intensity,
        pdf,
        np.cumsum(pdf),
        0.0,
        0.0,
        0.05,
        0.0,
        "legacy_intensity",
    )
    parameters, fitted = fit_generalized_radial_profile(profile)
    assert parameters[0] == pytest.approx(12.0, rel=1e-3)
    assert parameters[1] == pytest.approx(2.0, rel=1e-3)
    assert parameters[2] == pytest.approx(2.2, rel=1e-3)
    assert fitted == pytest.approx(intensity, rel=1e-3, abs=1e-6)


def test_roi_overlap_and_round_demo():
    from bl2_trap.beam import remove_planar_background, roi_background, roi_mask

    image = np.load(ROOT / "data" / "public_demo" / "synthetic_beam.npy")
    boxes = [(0, 101, 0, 12), (0, 12, 0, 101), (90, 101, 85, 101)]
    selected = image[roi_mask(image.shape, boxes)]
    assert roi_background(image, boxes) == pytest.approx(selected.mean())
    assert roi_background(image, boxes, statistic="median") == pytest.approx(np.median(selected))
    corrected, _, coeff = remove_planar_background(image, boxes)
    np.testing.assert_allclose(coeff, [135.7, 0.18, -0.11], atol=1e-10)
    crop = corrected
    np.testing.assert_allclose(crop, np.rot90(crop), atol=1e-9)
    assert crop[50, 50] == pytest.approx(51000)
