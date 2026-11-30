"""Application service workflows for image intelligence and carrier inspection."""

from __future__ import annotations

from collections.abc import Sequence

from vault.core.imaging import (
    ImageAnalysisReport,
    ImageMetadata,
    ImageSource,
    ManualRegionValidationResult,
    PayloadAllocationPlan,
    RegionBounds,
    analyze_image,
    inspect_image_metadata,
    plan_payload_regions,
    validate_manual_region,
    validate_manual_regions,
)


def inspect_carrier_image(
    source: ImageSource,
    *,
    region_size: int = 64,
    min_edge_size: int = 16,
    top_k: int = 5,
    bits_per_channel: int = 1,
    include_alpha: bool = False,
    min_suitability_score: float = 25.0,
    safety_factor: float = 0.85,
) -> ImageAnalysisReport:
    """Analyze a candidate carrier image and return ranked region recommendations."""
    return analyze_image(
        source,
        region_size=region_size,
        min_edge_size=min_edge_size,
        top_k=top_k,
        bits_per_channel=bits_per_channel,
        include_alpha=include_alpha,
        min_suitability_score=min_suitability_score,
        safety_factor=safety_factor,
    )


def get_carrier_metadata(source: ImageSource) -> ImageMetadata:
    """Validate and extract normalized metadata for a candidate carrier image."""
    return inspect_image_metadata(source)


def recommend_regions_for_payload(
    source: ImageSource,
    payload_bytes: int,
    *,
    region_size: int = 64,
    min_edge_size: int = 16,
    bits_per_channel: int = 1,
    include_alpha: bool = False,
    min_suitability_score: float = 25.0,
    safety_factor: float = 0.85,
) -> PayloadAllocationPlan:
    """Select ranked carrier regions sufficient to hold a target payload byte size."""
    return plan_payload_regions(
        source,
        payload_bytes,
        region_size=region_size,
        min_edge_size=min_edge_size,
        bits_per_channel=bits_per_channel,
        include_alpha=include_alpha,
        min_suitability_score=min_suitability_score,
        safety_factor=safety_factor,
    )


def check_manual_region(
    source: ImageSource,
    x: int,
    y: int,
    width: int,
    height: int,
    *,
    payload_bytes: int | None = None,
    region_size: int = 64,
    min_edge_size: int = 16,
    bits_per_channel: int = 1,
    include_alpha: bool = False,
    min_suitability_score: float = 25.0,
    safety_factor: float = 0.85,
    min_region_dim: int = 8,
) -> ManualRegionValidationResult:
    """Validate a manually chosen region and evaluate its suitability and capacity."""
    return validate_manual_region(
        source,
        x,
        y,
        width,
        height,
        payload_bytes=payload_bytes,
        region_size=region_size,
        min_edge_size=min_edge_size,
        bits_per_channel=bits_per_channel,
        include_alpha=include_alpha,
        min_suitability_score=min_suitability_score,
        safety_factor=safety_factor,
        min_region_dim=min_region_dim,
    )


def check_manual_regions(
    source: ImageSource,
    regions: Sequence[RegionBounds | tuple[int, int, int, int]],
    *,
    payload_bytes: int | None = None,
    region_size: int = 64,
    min_edge_size: int = 16,
    bits_per_channel: int = 1,
    include_alpha: bool = False,
    min_suitability_score: float = 25.0,
    safety_factor: float = 0.85,
    min_region_dim: int = 8,
) -> list[ManualRegionValidationResult]:
    """Validate multiple manually chosen regions, checking bounds, suitability, and overlaps."""
    return validate_manual_regions(
        source,
        regions,
        payload_bytes=payload_bytes,
        region_size=region_size,
        min_edge_size=min_edge_size,
        bits_per_channel=bits_per_channel,
        include_alpha=include_alpha,
        min_suitability_score=min_suitability_score,
        safety_factor=safety_factor,
        min_region_dim=min_region_dim,
    )
