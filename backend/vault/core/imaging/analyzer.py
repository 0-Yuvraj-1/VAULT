"""Region partitioning, deterministic ranking, recommendations, and manual region validation."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace

from vault.core.imaging.capacity import (
    DEFAULT_BITS_PER_CHANNEL,
    DEFAULT_MIN_SUITABILITY_SCORE,
    DEFAULT_SAFETY_FACTOR,
    estimate_image_capacity,
    estimate_region_capacity,
)
from vault.core.imaging.exceptions import RegionValidationError
from vault.core.imaging.loader import (
    DEFAULT_MAX_IMAGE_BYTES,
    DEFAULT_MAX_IMAGE_PIXELS,
    ImageSource,
    load_image,
)
from vault.core.imaging.models import (
    ImageAnalysisReport,
    LoadedImage,
    ManualRegionValidationResult,
    PayloadAllocationPlan,
    RankedRegionRecommendation,
    RegionAnalysis,
    RegionBounds,
)
from vault.core.imaging.scoring import (
    SCORING_NOTES,
    classify_suitability_tier,
    compute_region_metrics,
    score_region_metrics,
)

DEFAULT_REGION_SIZE = 64
DEFAULT_MIN_EDGE_SIZE = 16
DEFAULT_TOP_K = 5
DEFAULT_MIN_MANUAL_DIM = 8


def _axis_intervals(total: int, step: int, min_tail: int) -> list[tuple[int, int]]:
    """Split a 1D span [0, total) into contiguous (start, length) intervals."""
    if total <= step:
        return [(0, total)]

    intervals: list[tuple[int, int]] = []
    pos = 0
    while pos < total:
        remaining = total - pos
        if remaining <= step:
            if remaining < min_tail and intervals:
                prev_start, prev_len = intervals.pop()
                intervals.append((prev_start, prev_len + remaining))
            else:
                intervals.append((pos, remaining))
            break
        intervals.append((pos, step))
        pos += step
    return intervals


def partition_image_regions(
    width: int,
    height: int,
    *,
    region_size: int = DEFAULT_REGION_SIZE,
    min_edge_size: int = DEFAULT_MIN_EDGE_SIZE,
) -> list[tuple[int, int, RegionBounds]]:
    """Partition an image into deterministic non-overlapping row-major regions.

    Narrow trailing edge slices smaller than ``min_edge_size`` are merged into the
    adjacent region so edge strips do not produce degenerate tiny tiles.
    """
    if width <= 0 or height <= 0:
        raise RegionValidationError(f"Image dimensions must be positive, got {width}x{height}.")
    if region_size < 8:
        raise RegionValidationError(f"region_size must be at least 8 pixels, got {region_size}.")
    if min_edge_size < 1:
        raise RegionValidationError(f"min_edge_size must be positive, got {min_edge_size}.")

    x_spans = _axis_intervals(width, region_size, min_edge_size)
    y_spans = _axis_intervals(height, region_size, min_edge_size)

    partitions: list[tuple[int, int, RegionBounds]] = []
    for row, (y, h) in enumerate(y_spans):
        for col, (x, w) in enumerate(x_spans):
            partitions.append((row, col, RegionBounds(x=x, y=y, width=w, height=h)))
    return partitions


def analyze_region(
    loaded_image: LoadedImage,
    bounds: RegionBounds,
    *,
    region_id: str | None = None,
    row: int = 0,
    col: int = 0,
    bits_per_channel: int = DEFAULT_BITS_PER_CHANNEL,
    include_alpha: bool = False,
    min_suitability_score: float = DEFAULT_MIN_SUITABILITY_SCORE,
    safety_factor: float = DEFAULT_SAFETY_FACTOR,
) -> RegionAnalysis:
    """Compute deterministic metrics, suitability score, and capacity for a single region."""
    if (
        bounds.x < 0
        or bounds.y < 0
        or bounds.width <= 0
        or bounds.height <= 0
        or bounds.x2 > loaded_image.width
        or bounds.y2 > loaded_image.height
    ):
        raise RegionValidationError(
            f"Region {bounds} is outside image bounds {loaded_image.width}x{loaded_image.height}."
        )

    patch = loaded_image.pixels[bounds.y : bounds.y2, bounds.x : bounds.x2]
    metrics = compute_region_metrics(patch)
    score, tier, reasons = score_region_metrics(metrics)
    capacity = estimate_region_capacity(
        bounds.width,
        bounds.height,
        loaded_image.channels,
        bits_per_channel=bits_per_channel,
        include_alpha=include_alpha,
        suitability_score=score,
        min_suitability_score=min_suitability_score,
        safety_factor=safety_factor,
    )

    resolved_id = region_id or f"r{row}_c{col}"
    return RegionAnalysis(
        region_id=resolved_id,
        row=row,
        col=col,
        bounds=bounds,
        score=score,
        tier=tier,
        metrics=metrics,
        capacity=capacity,
        reasons=reasons,
        rank=None,
    )


def score_and_rank_regions(
    loaded_image: LoadedImage,
    *,
    region_size: int = DEFAULT_REGION_SIZE,
    min_edge_size: int = DEFAULT_MIN_EDGE_SIZE,
    bits_per_channel: int = DEFAULT_BITS_PER_CHANNEL,
    include_alpha: bool = False,
    min_suitability_score: float = DEFAULT_MIN_SUITABILITY_SCORE,
    safety_factor: float = DEFAULT_SAFETY_FACTOR,
) -> list[RegionAnalysis]:
    """Partition an image into regions, score each deterministically, and rank best-first.

    Tie-breaking order: highest score -> highest safe byte capacity -> top-most (y) -> left-most (x).
    """
    partitions = partition_image_regions(
        loaded_image.width,
        loaded_image.height,
        region_size=region_size,
        min_edge_size=min_edge_size,
    )
    analyzed = [
        analyze_region(
            loaded_image,
            bounds,
            region_id=f"r{row}_c{col}",
            row=row,
            col=col,
            bits_per_channel=bits_per_channel,
            include_alpha=include_alpha,
            min_suitability_score=min_suitability_score,
            safety_factor=safety_factor,
        )
        for row, col, bounds in partitions
    ]

    analyzed.sort(
        key=lambda region: (
            -region.score,
            -region.capacity.safe_bytes,
            region.bounds.y,
            region.bounds.x,
        )
    )

    return [replace(region, rank=idx) for idx, region in enumerate(analyzed, start=1)]


def _build_recommendation_rationale(region: RegionAnalysis) -> str:
    """Format a deterministic human-readable rationale for a ranked region."""
    reason_text = ", ".join(region.reasons).replace("_", " ")
    return (
        f"Rank #{region.rank} ({region.tier} suitability, score {region.score:.2f}/100) at "
        f"({region.bounds.x}, {region.bounds.y}, {region.bounds.width}x{region.bounds.height}): "
        f"{reason_text}; safe capacity ~{region.capacity.safe_bytes} bytes "
        f"({region.capacity.raw_bytes} raw bytes)."
    )


def recommend_regions(
    ranked_regions: Sequence[RegionAnalysis],
    *,
    top_k: int = DEFAULT_TOP_K,
    min_score: float = DEFAULT_MIN_SUITABILITY_SCORE,
) -> list[RankedRegionRecommendation]:
    """Return up to ``top_k`` ranked region recommendations meeting ``min_score``."""
    if top_k <= 0:
        raise RegionValidationError(f"top_k must be positive, got {top_k}.")

    qualifying = [region for region in ranked_regions if region.score >= min_score]
    selected = qualifying[:top_k]
    return [
        RankedRegionRecommendation(
            rank=region.rank if region.rank is not None else idx,
            region=region,
            rationale=_build_recommendation_rationale(region),
        )
        for idx, region in enumerate(selected, start=1)
    ]


def plan_payload_regions(
    source: ImageSource,
    payload_bytes: int,
    *,
    region_size: int = DEFAULT_REGION_SIZE,
    min_edge_size: int = DEFAULT_MIN_EDGE_SIZE,
    bits_per_channel: int = DEFAULT_BITS_PER_CHANNEL,
    include_alpha: bool = False,
    min_suitability_score: float = DEFAULT_MIN_SUITABILITY_SCORE,
    safety_factor: float = DEFAULT_SAFETY_FACTOR,
    max_bytes: int = DEFAULT_MAX_IMAGE_BYTES,
    max_pixels: int = DEFAULT_MAX_IMAGE_PIXELS,
) -> PayloadAllocationPlan:
    """Select the minimal set of top-ranked regions needed to hold ``payload_bytes``."""
    if payload_bytes < 0:
        raise RegionValidationError(f"payload_bytes must be non-negative, got {payload_bytes}.")

    loaded = load_image(source, max_bytes=max_bytes, max_pixels=max_pixels)
    ranked = score_and_rank_regions(
        loaded,
        region_size=region_size,
        min_edge_size=min_edge_size,
        bits_per_channel=bits_per_channel,
        include_alpha=include_alpha,
        min_suitability_score=min_suitability_score,
        safety_factor=safety_factor,
    )
    total_capacity, recommended_capacity = estimate_image_capacity(
        loaded,
        ranked,
        bits_per_channel=bits_per_channel,
        include_alpha=include_alpha,
        min_suitability_score=min_suitability_score,
        safety_factor=safety_factor,
    )

    selected: list[RegionAnalysis] = []
    accumulated = 0
    for region in ranked:
        if region.score < min_suitability_score:
            continue
        if accumulated >= payload_bytes > 0:
            break
        if payload_bytes == 0:
            break
        selected.append(region)
        accumulated += region.capacity.safe_bytes

    fits_in_recommended = (
        recommended_capacity.safe_bytes > 0
        if payload_bytes == 0
        else accumulated >= payload_bytes
    )
    fits_in_raw = total_capacity.raw_bytes >= payload_bytes
    remaining = max(0, recommended_capacity.safe_bytes - accumulated)

    warnings: list[str] = []
    if not loaded.is_lossless:
        warnings.append(
            f"Carrier format {loaded.format} uses lossy compression; spatial LSB embedding "
            "will likely be corrupted unless converted to a lossless format before embedding."
        )
    if payload_bytes == 0 and recommended_capacity.safe_bytes == 0:
        warnings.append(
            f"No regions met the minimum suitability score ({min_suitability_score:.2f}); "
            "carrier has zero recommended safe capacity."
        )
    elif not fits_in_recommended:
        if fits_in_raw:
            warnings.append(
                f"Payload ({payload_bytes} bytes) exceeds safe capacity of suitable regions "
                f"({recommended_capacity.safe_bytes} bytes), though whole-image raw capacity is "
                f"{total_capacity.raw_bytes} bytes. Consider a larger carrier, fewer framing "
                "constraints, or higher bits_per_channel with higher distortion risk."
            )
        else:
            warnings.append(
                f"Payload ({payload_bytes} bytes) exceeds whole-image raw capacity "
                f"({total_capacity.raw_bytes} bytes) at {bits_per_channel} bpc."
            )

    return PayloadAllocationPlan(
        payload_bytes=payload_bytes,
        bits_per_channel=bits_per_channel,
        fits_in_recommended=fits_in_recommended,
        fits_in_raw=fits_in_raw,
        selected_regions=tuple(selected),
        total_selected_capacity_bytes=accumulated,
        remaining_capacity_bytes=remaining,
        warnings=tuple(warnings),
    )


def _evaluate_manual_region_loaded(
    loaded: LoadedImage,
    x: int,
    y: int,
    width: int,
    height: int,
    *,
    ranked_grid: Sequence[RegionAnalysis],
    payload_bytes: int | None,
    bits_per_channel: int,
    include_alpha: bool,
    min_suitability_score: float,
    safety_factor: float,
    min_region_dim: int,
) -> ManualRegionValidationResult:
    """Validate and score a single manually specified region against a loaded image."""
    bounds = RegionBounds(x=x, y=y, width=width, height=height)
    errors: list[str] = []

    if x < 0 or y < 0:
        errors.append(f"Region origin ({x}, {y}) must be non-negative.")
    if width <= 0 or height <= 0:
        errors.append(f"Region dimensions ({width}x{height}) must be positive.")
    elif width < min_region_dim or height < min_region_dim:
        errors.append(
            f"Region dimensions ({width}x{height}) are smaller than minimum "
            f"{min_region_dim}x{min_region_dim}."
        )
    if x + width > loaded.width or y + height > loaded.height:
        errors.append(
            f"Region [{x}:{x + width}, {y}:{y + height}] exceeds image dimensions "
            f"{loaded.width}x{loaded.height}."
        )

    if errors:
        return ManualRegionValidationResult(
            is_valid=False,
            bounds=bounds,
            errors=tuple(errors),
            warnings=(),
        )

    analysis = analyze_region(
        loaded,
        bounds,
        region_id="manual",
        row=0,
        col=0,
        bits_per_channel=bits_per_channel,
        include_alpha=include_alpha,
        min_suitability_score=min_suitability_score,
        safety_factor=safety_factor,
    )

    higher_scoring = sum(1 for item in ranked_grid if item.score > analysis.score)
    relative_rank = higher_scoring + 1

    warnings: list[str] = []
    if not loaded.is_lossless:
        warnings.append(
            f"Carrier format {loaded.format} is lossy; spatial embedding in this region is fragile."
        )
    if analysis.score < min_suitability_score:
        warnings.append(
            f"Manual region scored {analysis.score:.2f}/100 ({analysis.tier}), below the "
            f"recommended minimum threshold ({min_suitability_score:.2f})."
        )
    if "low_texture_flat_region" in analysis.reasons:
        warnings.append("Manual region contains large flat/smooth areas with weak masking.")
    if "high_saturation_clipping" in analysis.reasons:
        warnings.append(
            "Manual region has heavy near-black or near-white pixel clipping; embedding may cause artifacts."
        )

    fits_payload: bool | None = None
    if payload_bytes is not None:
        if payload_bytes < 0:
            raise RegionValidationError(f"payload_bytes must be non-negative, got {payload_bytes}.")
        fits_payload = analysis.capacity.safe_bytes >= payload_bytes
        if not fits_payload:
            warnings.append(
                f"Manual region safe capacity ({analysis.capacity.safe_bytes} bytes, raw "
                f"{analysis.capacity.raw_bytes} bytes) is insufficient for {payload_bytes}-byte payload."
            )

    return ManualRegionValidationResult(
        is_valid=True,
        bounds=bounds,
        errors=(),
        warnings=tuple(warnings),
        region_analysis=analysis,
        capacity=analysis.capacity,
        fits_payload=fits_payload,
        relative_rank_among_grid=relative_rank,
        total_grid_regions=len(ranked_grid),
    )


def validate_manual_region(
    source: ImageSource,
    x: int,
    y: int,
    width: int,
    height: int,
    *,
    payload_bytes: int | None = None,
    region_size: int = DEFAULT_REGION_SIZE,
    min_edge_size: int = DEFAULT_MIN_EDGE_SIZE,
    bits_per_channel: int = DEFAULT_BITS_PER_CHANNEL,
    include_alpha: bool = False,
    min_suitability_score: float = DEFAULT_MIN_SUITABILITY_SCORE,
    safety_factor: float = DEFAULT_SAFETY_FACTOR,
    min_region_dim: int = DEFAULT_MIN_MANUAL_DIM,
    max_bytes: int = DEFAULT_MAX_IMAGE_BYTES,
    max_pixels: int = DEFAULT_MAX_IMAGE_PIXELS,
) -> ManualRegionValidationResult:
    """Validate user-supplied region coordinates and evaluate suitability and capacity."""
    loaded = load_image(source, max_bytes=max_bytes, max_pixels=max_pixels)
    ranked_grid = score_and_rank_regions(
        loaded,
        region_size=region_size,
        min_edge_size=min_edge_size,
        bits_per_channel=bits_per_channel,
        include_alpha=include_alpha,
        min_suitability_score=min_suitability_score,
        safety_factor=safety_factor,
    )
    return _evaluate_manual_region_loaded(
        loaded,
        x,
        y,
        width,
        height,
        ranked_grid=ranked_grid,
        payload_bytes=payload_bytes,
        bits_per_channel=bits_per_channel,
        include_alpha=include_alpha,
        min_suitability_score=min_suitability_score,
        safety_factor=safety_factor,
        min_region_dim=min_region_dim,
    )


def validate_manual_regions(
    source: ImageSource,
    regions: Sequence[RegionBounds | tuple[int, int, int, int]],
    *,
    payload_bytes: int | None = None,
    region_size: int = DEFAULT_REGION_SIZE,
    min_edge_size: int = DEFAULT_MIN_EDGE_SIZE,
    bits_per_channel: int = DEFAULT_BITS_PER_CHANNEL,
    include_alpha: bool = False,
    min_suitability_score: float = DEFAULT_MIN_SUITABILITY_SCORE,
    safety_factor: float = DEFAULT_SAFETY_FACTOR,
    min_region_dim: int = DEFAULT_MIN_MANUAL_DIM,
    max_bytes: int = DEFAULT_MAX_IMAGE_BYTES,
    max_pixels: int = DEFAULT_MAX_IMAGE_PIXELS,
) -> list[ManualRegionValidationResult]:
    """Validate multiple user-supplied regions, including pairwise overlap detection."""
    loaded = load_image(source, max_bytes=max_bytes, max_pixels=max_pixels)
    ranked_grid = score_and_rank_regions(
        loaded,
        region_size=region_size,
        min_edge_size=min_edge_size,
        bits_per_channel=bits_per_channel,
        include_alpha=include_alpha,
        min_suitability_score=min_suitability_score,
        safety_factor=safety_factor,
    )

    normalized_bounds = [
        item if isinstance(item, RegionBounds) else RegionBounds(*item) for item in regions
    ]
    results = [
        _evaluate_manual_region_loaded(
            loaded,
            b.x,
            b.y,
            b.width,
            b.height,
            ranked_grid=ranked_grid,
            payload_bytes=payload_bytes,
            bits_per_channel=bits_per_channel,
            include_alpha=include_alpha,
            min_suitability_score=min_suitability_score,
            safety_factor=safety_factor,
            min_region_dim=min_region_dim,
        )
        for b in normalized_bounds
    ]

    # Annotate pairwise intersections among geometrically valid regions.
    overlap_indices: dict[int, list[int]] = {}
    for i in range(len(results)):
        if not results[i].is_valid:
            continue
        for j in range(i + 1, len(results)):
            if not results[j].is_valid:
                continue
            if results[i].bounds.intersects(results[j].bounds):
                overlap_indices.setdefault(i, []).append(j)
                overlap_indices.setdefault(j, []).append(i)

    for idx, peers in overlap_indices.items():
        peer_list = ", ".join(str(p) for p in peers)
        extra_warning = f"Region overlaps with manual region index {peer_list}."
        results[idx] = replace(
            results[idx],
            warnings=results[idx].warnings + (extra_warning,),
        )

    return results


def analyze_image(
    source: ImageSource,
    *,
    region_size: int = DEFAULT_REGION_SIZE,
    min_edge_size: int = DEFAULT_MIN_EDGE_SIZE,
    top_k: int = DEFAULT_TOP_K,
    bits_per_channel: int = DEFAULT_BITS_PER_CHANNEL,
    include_alpha: bool = False,
    min_suitability_score: float = DEFAULT_MIN_SUITABILITY_SCORE,
    safety_factor: float = DEFAULT_SAFETY_FACTOR,
    max_bytes: int = DEFAULT_MAX_IMAGE_BYTES,
    max_pixels: int = DEFAULT_MAX_IMAGE_PIXELS,
) -> ImageAnalysisReport:
    """Run full deterministic image intelligence analysis on a candidate carrier image."""
    loaded = load_image(source, max_bytes=max_bytes, max_pixels=max_pixels)
    ranked_regions = score_and_rank_regions(
        loaded,
        region_size=region_size,
        min_edge_size=min_edge_size,
        bits_per_channel=bits_per_channel,
        include_alpha=include_alpha,
        min_suitability_score=min_suitability_score,
        safety_factor=safety_factor,
    )

    total_area = sum(region.bounds.area for region in ranked_regions)
    overall_score = round(
        sum(region.score * region.bounds.area for region in ranked_regions) / float(total_area),
        2,
    )
    overall_tier = classify_suitability_tier(overall_score)

    total_capacity, recommended_capacity = estimate_image_capacity(
        loaded,
        ranked_regions,
        bits_per_channel=bits_per_channel,
        include_alpha=include_alpha,
        min_suitability_score=min_suitability_score,
        safety_factor=safety_factor,
    )
    recommendations = recommend_regions(
        ranked_regions,
        top_k=top_k,
        min_score=min_suitability_score,
    )

    warnings: list[str] = []
    if not loaded.is_lossless:
        warnings.append(
            f"Image format {loaded.format} is lossy; re-saving as lossy {loaded.format} "
            "destroys spatial LSB payloads. Use a lossless format such as PNG."
        )
    if loaded.has_alpha and not include_alpha:
        warnings.append(
            "Alpha channel detected and excluded from capacity estimates to preserve transparency."
        )
    if loaded.original_mode == "P":
        warnings.append(
            "Source image uses an indexed palette ('P'); normalized to RGB/RGBA for spatial analysis."
        )
    if not recommendations:
        warnings.append(
            f"No regions met the minimum suitability score ({min_suitability_score:.2f}); "
            "carrier image lacks sufficient texture or has excessive flat/clipped areas."
        )
    if loaded.width < 128 or loaded.height < 128:
        warnings.append(
            f"Small carrier dimensions ({loaded.width}x{loaded.height}) limit spatial payload capacity."
        )

    return ImageAnalysisReport(
        metadata=loaded.to_metadata(),
        overall_score=overall_score,
        overall_tier=overall_tier,
        total_capacity=total_capacity,
        recommended_capacity=recommended_capacity,
        regions=tuple(ranked_regions),
        recommendations=tuple(recommendations),
        warnings=tuple(warnings),
        scoring_notes=SCORING_NOTES,
    )
