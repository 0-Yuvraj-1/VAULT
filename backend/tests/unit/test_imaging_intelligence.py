"""Unit tests for region scoring, ranking, recommendations, capacity, and manual validation."""

from __future__ import annotations

from io import BytesIO

import numpy as np
import pytest
from PIL import Image

from vault.core.imaging import (
    RegionBounds,
    RegionValidationError,
    analyze_image,
    compute_region_metrics,
    estimate_region_capacity,
    load_image,
    partition_image_regions,
    plan_payload_regions,
    recommend_regions,
    score_and_rank_regions,
    score_region_metrics,
    validate_manual_region,
    validate_manual_regions,
)
from vault.services import (
    check_manual_region,
    check_manual_regions,
    get_carrier_metadata,
    inspect_carrier_image,
    recommend_regions_for_payload,
)


def _to_png_bytes(pixels: np.ndarray, mode: str = "RGB") -> bytes:
    buf = BytesIO()
    Image.fromarray(pixels, mode=mode).save(buf, format="PNG")
    return buf.getvalue()


def _make_mixed_quadrant_image(seed: int = 42) -> np.ndarray:
    """Create a 128x128 RGB image with 4 distinct 64x64 regions.

    - Top-left (0, 0): solid flat gray (unsuitable)
    - Top-right (64, 0): smooth horizontal gradient (low suitability)
    - Bottom-left (0, 64): clipped pure white (0/255 extreme -> unsuitable)
    - Bottom-right (64, 64): rich textured mid-tone noise (high suitability)
    """
    canvas = np.zeros((128, 128, 3), dtype=np.uint8)
    # Top-left: flat mid-gray
    canvas[:64, :64, :] = 128

    # Top-right: smooth gradient
    grad = np.linspace(40, 210, 64, dtype=np.uint8)
    canvas[:64, 64:, :] = np.broadcast_to(grad[None, :, None], (64, 64, 3))

    # Bottom-left: clipped white
    canvas[64:, :64, :] = 255

    # Bottom-right: textured noise in safe mid-tone band
    rng = np.random.default_rng(seed)
    canvas[64:, 64:, :] = rng.integers(30, 225, size=(64, 64, 3), dtype=np.uint8)
    return canvas


def test_partition_handles_non_multiple_dimensions() -> None:
    partitions = partition_image_regions(140, 135, region_size=64, min_edge_size=16)
    # 140 -> [0..64), [64..140) (12px tail merged); 135 -> [0..64), [64..135) (7px tail merged)
    assert len(partitions) == 4
    covered_area = sum(bounds.area for _, _, bounds in partitions)
    assert covered_area == 140 * 135


def test_scoring_orders_textured_above_gradient_flat_and_clipped() -> None:
    mixed = _make_mixed_quadrant_image()

    flat_metrics = compute_region_metrics(mixed[:64, :64])
    grad_metrics = compute_region_metrics(mixed[:64, 64:])
    clipped_metrics = compute_region_metrics(mixed[64:, :64])
    textured_metrics = compute_region_metrics(mixed[64:, 64:])

    flat_score, flat_tier, flat_reasons = score_region_metrics(flat_metrics)
    grad_score, _, _ = score_region_metrics(grad_metrics)
    clipped_score, clipped_tier, clipped_reasons = score_region_metrics(clipped_metrics)
    tex_score, tex_tier, tex_reasons = score_region_metrics(textured_metrics)

    assert tex_score > grad_score > flat_score
    assert tex_score >= 65.0
    assert tex_tier == "high"
    assert "high_gradient_texture" in tex_reasons

    assert flat_score == 0.0
    assert flat_tier == "unsuitable"
    assert "low_texture_flat_region" in flat_reasons

    assert clipped_score == 0.0
    assert clipped_tier == "unsuitable"
    assert "high_saturation_clipping" in clipped_reasons


def test_region_ranking_is_deterministic_and_identifies_best_quadrant() -> None:
    raw = _to_png_bytes(_make_mixed_quadrant_image())

    report_a = analyze_image(raw, region_size=64, top_k=3)
    report_b = analyze_image(raw, region_size=64, top_k=3)

    assert report_a.to_dict() == report_b.to_dict()
    assert len(report_a.regions) == 4

    top_region = report_a.regions[0]
    assert top_region.rank == 1
    assert top_region.bounds == RegionBounds(x=64, y=64, width=64, height=64)
    assert top_region.tier == "high"

    # Only textured quadrant (and optionally gradient if >= threshold) should be recommended
    assert len(report_a.recommendations) >= 1
    assert report_a.recommendations[0].rank == 1
    assert report_a.recommendations[0].region.bounds == RegionBounds(x=64, y=64, width=64, height=64)
    assert "Rank #1" in report_a.recommendations[0].rationale


def test_flat_image_produces_no_recommendations_and_warning() -> None:
    flat = np.full((128, 128, 3), 120, dtype=np.uint8)
    report = analyze_image(_to_png_bytes(flat), region_size=64)

    assert report.overall_score == 0.0
    assert report.overall_tier == "unsuitable"
    assert len(report.recommendations) == 0
    assert report.recommended_capacity.safe_bytes == 0
    assert any("No regions met the minimum suitability score" in w for w in report.warnings)


def test_capacity_estimation_and_alpha_exclusion() -> None:
    est_rgb = estimate_region_capacity(64, 64, 3, bits_per_channel=1, safety_factor=0.85)
    assert est_rgb.raw_bits == 64 * 64 * 3
    assert est_rgb.raw_bytes == (64 * 64 * 3) // 8
    assert est_rgb.safe_bytes == int(est_rgb.raw_bits * 0.85) // 8

    est_rgba_default = estimate_region_capacity(64, 64, 4, bits_per_channel=1, include_alpha=False)
    assert est_rgba_default.usable_channels == 3
    assert est_rgba_default.raw_bits == est_rgb.raw_bits

    est_rgba_with_alpha = estimate_region_capacity(
        64, 64, 4, bits_per_channel=2, include_alpha=True
    )
    assert est_rgba_with_alpha.usable_channels == 4
    assert est_rgba_with_alpha.raw_bits == 64 * 64 * 4 * 2

    est_unsuitable = estimate_region_capacity(
        64, 64, 3, suitability_score=10.0, min_suitability_score=25.0
    )
    assert est_unsuitable.safe_bits == 0
    assert est_unsuitable.safe_bytes == 0


def test_payload_allocation_plan_selects_ranked_regions() -> None:
    raw = _to_png_bytes(_make_mixed_quadrant_image())

    # 64x64x3 * 1 bpc = 1536 raw bytes, ~1305 safe bytes in the textured quadrant.
    small_plan = plan_payload_regions(raw, payload_bytes=800, region_size=64)
    assert small_plan.fits_in_recommended is True
    assert small_plan.fits_in_raw is True
    assert len(small_plan.selected_regions) == 1
    assert small_plan.selected_regions[0].bounds == RegionBounds(x=64, y=64, width=64, height=64)

    # Larger than textured quadrant capacity -> cannot fit in recommended, fits in raw whole image
    medium_plan = plan_payload_regions(raw, payload_bytes=3000, region_size=64)
    assert medium_plan.fits_in_recommended is False
    assert medium_plan.fits_in_raw is True
    assert any("exceeds safe capacity" in w for w in medium_plan.warnings)

    # Larger than whole-image raw capacity (6144 bytes)
    huge_plan = plan_payload_regions(raw, payload_bytes=10_000, region_size=64)
    assert huge_plan.fits_in_recommended is False
    assert huge_plan.fits_in_raw is False
    assert any("exceeds whole-image raw capacity" in w for w in huge_plan.warnings)


def test_manual_region_validation_valid_invalid_and_overlaps() -> None:
    raw = _to_png_bytes(_make_mixed_quadrant_image())

    # Valid textured manual region
    good = validate_manual_region(raw, 64, 64, 64, 64, payload_bytes=500, region_size=64)
    assert good.is_valid is True
    assert good.errors == ()
    assert good.fits_payload is True
    assert good.relative_rank_among_grid == 1
    assert good.total_grid_regions == 4
    assert good.region_analysis is not None
    assert good.region_analysis.tier == "high"

    # Valid flat manual region -> warns about low suitability
    flat_res = validate_manual_region(raw, 0, 0, 64, 64, payload_bytes=500, region_size=64)
    assert flat_res.is_valid is True
    assert flat_res.fits_payload is False
    assert any("below the recommended minimum" in w for w in flat_res.warnings)

    # Invalid bounds (out of range and negative origin)
    out_of_bounds = validate_manual_region(raw, 100, 100, 64, 64)
    assert out_of_bounds.is_valid is False
    assert len(out_of_bounds.errors) == 1

    neg = validate_manual_region(raw, -5, 0, 32, 32)
    assert neg.is_valid is False
    assert any("non-negative" in err for err in neg.errors)

    # Batch validation detects overlap
    batch = validate_manual_regions(
        raw,
        [RegionBounds(64, 64, 48, 48), (80, 80, 32, 32)],
    )
    assert len(batch) == 2
    assert all(item.is_valid for item in batch)
    assert any("overlaps" in w for w in batch[0].warnings)
    assert any("overlaps" in w for w in batch[1].warnings)


def test_service_layer_facades_and_json_serializability() -> None:
    rng = np.random.default_rng(99)
    textured = rng.integers(25, 230, size=(128, 128, 3), dtype=np.uint8)
    raw = _to_png_bytes(textured)

    meta = get_carrier_metadata(raw)
    assert meta.width == 128

    report = inspect_carrier_image(raw, region_size=64, top_k=2)
    report_dict = report.to_dict()
    assert len(report_dict["recommendations"]) == 2

    plan = recommend_regions_for_payload(raw, payload_bytes=1024, region_size=64)
    assert plan.fits_in_recommended is True
    assert plan.to_dict()["payload_bytes"] == 1024

    manual = check_manual_region(raw, 0, 0, 64, 64, payload_bytes=512)
    assert manual.is_valid is True
    assert manual.to_dict()["fits_payload"] is True

    batch = check_manual_regions(raw, [(0, 0, 64, 64), (64, 64, 64, 64)])
    assert len(batch) == 2

    # Verify tie-breaking stability on identical loaded object
    loaded = load_image(raw)
    ranked = score_and_rank_regions(loaded, region_size=64)
    assert [r.rank for r in ranked] == [1, 2, 3, 4]


def test_manual_region_validation_zero_small_negative_payload_and_exact_edge() -> None:
    raw = _to_png_bytes(_make_mixed_quadrant_image())

    zero_w = validate_manual_region(raw, 0, 0, 0, 32)
    assert zero_w.is_valid is False
    assert any("positive" in err for err in zero_w.errors)

    zero_h = validate_manual_region(raw, 0, 0, 32, 0)
    assert zero_h.is_valid is False
    assert any("positive" in err for err in zero_h.errors)

    too_small = validate_manual_region(raw, 0, 0, 4, 4, min_region_dim=8)
    assert too_small.is_valid is False
    assert any("smaller than minimum" in err for err in too_small.errors)

    exact_edge = validate_manual_region(raw, 64, 64, 64, 64)
    assert exact_edge.is_valid is True
    assert exact_edge.bounds.x2 == 128
    assert exact_edge.bounds.y2 == 128

    with pytest.raises(RegionValidationError):
        validate_manual_region(raw, 64, 64, 32, 32, payload_bytes=-1)


def test_manual_regions_mixed_valid_invalid_and_adjacent_non_overlapping() -> None:
    raw = _to_png_bytes(_make_mixed_quadrant_image())

    results = validate_manual_regions(
        raw,
        [
            (0, 0, 64, 64),
            (64, 0, 64, 64),
            (100, 100, 64, 64),  # invalid out-of-bounds
        ],
    )
    assert results[0].is_valid is True
    assert results[1].is_valid is True
    assert results[2].is_valid is False
    assert not any("overlaps" in w for w in results[0].warnings)
    assert not any("overlaps" in w for w in results[1].warnings)


def test_analyze_image_rgba_alpha_warning_and_small_image() -> None:
    rng = np.random.default_rng(13)
    rgba = rng.integers(30, 220, size=(24, 24, 4), dtype=np.uint8)
    raw = _to_png_bytes(rgba, mode="RGBA")

    report = analyze_image(raw, region_size=64)
    assert len(report.regions) == 1
    assert report.regions[0].bounds == RegionBounds(x=0, y=0, width=24, height=24)
    assert any("Alpha channel detected" in w for w in report.warnings)
    assert any("Small carrier dimensions" in w for w in report.warnings)


def test_invalid_capacity_and_analyzer_parameters() -> None:
    rng = np.random.default_rng(5)
    raw = _to_png_bytes(rng.integers(30, 220, size=(64, 64, 3), dtype=np.uint8))

    with pytest.raises(RegionValidationError):
        estimate_region_capacity(32, 32, 3, bits_per_channel=0)
    with pytest.raises(RegionValidationError):
        estimate_region_capacity(32, 32, 3, bits_per_channel=5)
    with pytest.raises(RegionValidationError):
        estimate_region_capacity(32, 32, 3, safety_factor=0.0)
    with pytest.raises(RegionValidationError):
        estimate_region_capacity(32, 32, 3, safety_factor=1.5)
    with pytest.raises(RegionValidationError):
        partition_image_regions(64, 64, region_size=4)
    with pytest.raises(RegionValidationError):
        plan_payload_regions(raw, payload_bytes=-5)
    with pytest.raises(RegionValidationError):
        recommend_regions(score_and_rank_regions(load_image(raw)), top_k=0)


def test_tie_breaking_y_then_x_and_zero_payload_on_flat_image() -> None:
    rng = np.random.default_rng(77)
    tile = rng.integers(30, 220, size=(32, 32, 3), dtype=np.uint8)
    tiled = np.tile(tile, (2, 2, 1))
    ranked = score_and_rank_regions(load_image(tiled), region_size=32)

    assert [(r.bounds.x, r.bounds.y) for r in ranked] == [
        (0, 0),
        (32, 0),
        (0, 32),
        (32, 32),
    ]

    flat = np.full((64, 64, 3), 100, dtype=np.uint8)
    zero_plan = plan_payload_regions(_to_png_bytes(flat), payload_bytes=0, region_size=64)
    assert zero_plan.fits_in_recommended is False
    assert any("zero recommended safe capacity" in w for w in zero_plan.warnings)


def test_bit_to_byte_truncation_consistency_across_odd_regions() -> None:
    # 93x93 image partitioned into nine 31x31 tiles -> each tile has 2883 raw bits,
    # int(2883 * 0.85) = 2450 safe bits -> 306 safe bytes (with 2 dropped bits/tile).
    rng = np.random.default_rng(123)
    textured = rng.integers(30, 220, size=(93, 93, 3), dtype=np.uint8)
    raw = _to_png_bytes(textured)

    report = analyze_image(raw, region_size=31, min_edge_size=16)
    expected_safe_bytes = sum(r.capacity.safe_bytes for r in report.regions)
    assert report.recommended_capacity.safe_bytes == expected_safe_bytes

    plan_exact = plan_payload_regions(
        raw, payload_bytes=expected_safe_bytes, region_size=31, min_edge_size=16
    )
    assert plan_exact.fits_in_recommended is True
    assert plan_exact.total_selected_capacity_bytes >= expected_safe_bytes

    plan_over = plan_payload_regions(
        raw, payload_bytes=expected_safe_bytes + 1, region_size=31, min_edge_size=16
    )
    assert plan_over.fits_in_recommended is False
