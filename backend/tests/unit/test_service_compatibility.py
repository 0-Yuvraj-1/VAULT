"""Unit tests for backend adapter-compatible service functions."""

from __future__ import annotations

from io import BytesIO

import numpy as np
import pytest
from PIL import Image

from vault.core.imaging import ImageLoadError, ImageValidationError, RegionValidationError
from vault.services import (
    ImageAnalysisReport,
    RegionRecommendation,
    analyze_image,
    check_manual_region,
    get_carrier_metadata,
    inspect_carrier_image,
    recommend_regions,
    recommend_regions_for_payload,
)
from vault.services.image_analysis import (
    analyze_image as module_analyze_image,
)
from vault.services.image_analysis import (
    recommend_regions as module_recommend_regions,
)


def _make_textured_png(width: int = 256, height: int = 256, seed: int = 42) -> bytes:
    rng = np.random.default_rng(seed)
    arr = rng.integers(30, 225, size=(height, width, 3), dtype=np.uint8)
    buf = BytesIO()
    Image.fromarray(arr, mode="RGB").save(buf, format="PNG")
    return buf.getvalue()


def _make_mixed_quadrant_png(seed: int = 7) -> bytes:
    canvas = np.zeros((128, 128, 3), dtype=np.uint8)
    canvas[:64, :64, :] = 128
    grad = np.linspace(40, 210, 64, dtype=np.uint8)
    canvas[:64, 64:, :] = np.broadcast_to(grad[None, :, None], (64, 64, 3))
    canvas[64:, :64, :] = 255
    rng = np.random.default_rng(seed)
    canvas[64:, 64:, :] = rng.integers(30, 225, size=(64, 64, 3), dtype=np.uint8)
    buf = BytesIO()
    Image.fromarray(canvas, mode="RGB").save(buf, format="PNG")
    return buf.getvalue()


def _make_flat_png(width: int = 128, height: int = 128) -> bytes:
    arr = np.full((height, width, 3), 120, dtype=np.uint8)
    buf = BytesIO()
    Image.fromarray(arr, mode="RGB").save(buf, format="PNG")
    return buf.getvalue()


def test_exports_match_module_functions() -> None:
    assert analyze_image is module_analyze_image
    assert recommend_regions is module_recommend_regions


def test_analyze_image_returns_compatible_report() -> None:
    raw = _make_textured_png(128, 128)
    report = analyze_image(raw)

    assert isinstance(report, ImageAnalysisReport)
    assert report.width == 128
    assert report.height == 128
    assert report.format == "PNG"
    assert report.total_capacity_bytes == (128 * 128 * 3) // 8
    assert report.texture_score is not None and 0.0 <= report.texture_score <= 1.0
    assert report.edge_density is not None and 0.0 <= report.edge_density <= 1.0
    assert isinstance(report.metadata, dict)
    assert report.metadata["normalized_mode"] == "RGB"
    assert "recommended_capacity_bytes" in report.metadata


def test_recommend_regions_defaults_and_custom_max_regions() -> None:
    raw = _make_textured_png(256, 256)

    default_recs = recommend_regions(raw)
    assert isinstance(default_recs, list)
    assert len(default_recs) == 3
    assert all(isinstance(rec, RegionRecommendation) for rec in default_recs)
    assert all(
        rec.width > 0 and rec.height > 0 and rec.capacity_bytes > 0 and rec.reason
        for rec in default_recs
    )
    assert [r.score for r in default_recs] == sorted((r.score for r in default_recs), reverse=True)

    custom_recs = recommend_regions(raw, max_regions=5)
    assert len(custom_recs) == 5

    single_rec = recommend_regions(raw, max_regions=1)
    assert len(single_rec) == 1


def test_recommend_regions_with_payload_sizes_and_mixed_image() -> None:
    mixed = _make_mixed_quadrant_png()
    recs = recommend_regions(mixed, payload_size_bytes=500)
    assert len(recs) >= 1
    assert recs[0].x == 64
    assert recs[0].y == 64
    assert recs[0].width == 64
    assert recs[0].height == 64
    assert recs[0].capacity_bytes >= 500

    # Payload larger than a single 64x64 tile (~1305 safe bytes) scales candidate region size.
    large_png = _make_textured_png(256, 256)
    large_recs = recommend_regions(large_png, payload_size_bytes=2000, max_regions=2)
    assert len(large_recs) >= 1
    assert len(large_recs) <= 2
    assert all(rec.capacity_bytes >= 2000 for rec in large_recs)

    # Payload exceeding whole-image capacity returns no regions.
    impossible = recommend_regions(mixed, payload_size_bytes=100_000)
    assert impossible == []

    # All-flat image returns no suitable regions.
    flat = _make_flat_png(128, 128)
    assert recommend_regions(flat) == []


def test_compatibility_wrappers_validate_invalid_inputs() -> None:
    raw = _make_textured_png(128, 128)

    with pytest.raises(ImageLoadError):
        analyze_image(b"")
    with pytest.raises(ImageLoadError):
        analyze_image(b"invalid-bytes")
    with pytest.raises(ImageLoadError):
        analyze_image("not-bytes.png")  # type: ignore[arg-type]

    tiny_buf = BytesIO()
    Image.new("RGB", (4, 4), color=(100, 100, 100)).save(tiny_buf, format="PNG")
    with pytest.raises(ImageValidationError):
        analyze_image(tiny_buf.getvalue())

    with pytest.raises(ImageLoadError):
        recommend_regions(b"")
    with pytest.raises(ImageLoadError):
        recommend_regions("not-bytes.png")  # type: ignore[arg-type]
    with pytest.raises(RegionValidationError):
        recommend_regions(raw, max_regions=0)
    with pytest.raises(RegionValidationError):
        recommend_regions(raw, max_regions=-2)
    with pytest.raises(RegionValidationError):
        recommend_regions(raw, payload_size_bytes=0)
    with pytest.raises(RegionValidationError):
        recommend_regions(raw, payload_size_bytes=-10)


def test_existing_service_functions_remain_functional() -> None:
    raw = _make_textured_png(128, 128)
    assert get_carrier_metadata(raw).width == 128
    assert inspect_carrier_image(raw).metadata.width == 128
    assert recommend_regions_for_payload(raw, payload_bytes=500).fits_in_recommended is True
    assert check_manual_region(raw, 0, 0, 64, 64).is_valid is True
