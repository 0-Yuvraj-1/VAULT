"""Application service workflows and adapter-compatible wrappers for image intelligence."""

from __future__ import annotations

import math
from collections.abc import Sequence

from vault.core.imaging import (
    ImageAnalysisReport as CoreImageAnalysisReport,
)
from vault.core.imaging import (
    ImageLoadError,
    ImageMetadata,
    ImageSource,
    ManualRegionValidationResult,
    PayloadAllocationPlan,
    RegionAnalysis,
    RegionBounds,
    RegionValidationError,
    inspect_image_metadata,
    plan_payload_regions,
    validate_manual_region,
    validate_manual_regions,
)
from vault.core.imaging import (
    analyze_image as core_analyze_image,
)
from vault.services.interfaces import (
    ImageAnalysisReport,
    ImageAnalyzerPort,
    RegionRecommendation,
)

_DEFAULT_REGION_SIZE = 64
_DEFAULT_MIN_SUITABILITY_SCORE = 25.0
_DEFAULT_SAFETY_FACTOR = 0.85


def _ensure_image_bytes(image_bytes: bytes) -> bytes:
    """Validate that raw image bytes were provided."""
    if not isinstance(image_bytes, (bytes, bytearray, memoryview)):
        raise ImageLoadError(
            f"image_bytes must be bytes-like, got {type(image_bytes).__name__}."
        )
    return bytes(image_bytes)


def _format_region_reason(region: RegionAnalysis) -> str:
    """Format a concise deterministic reason string from an analyzed region."""
    reason_text = ", ".join(region.reasons).replace("_", " ")
    return (
        f"{region.tier.capitalize()} suitability (score {region.score:.2f}/100): {reason_text}; "
        f"safe capacity ~{region.capacity.safe_bytes} bytes"
    )


def _to_region_recommendation(
    region: RegionAnalysis,
    *,
    reason: str | None = None,
) -> RegionRecommendation:
    """Map a core RegionAnalysis to the service-interface RegionRecommendation."""
    return RegionRecommendation(
        x=region.bounds.x,
        y=region.bounds.y,
        width=region.bounds.width,
        height=region.bounds.height,
        score=round(region.score / 100.0, 4),
        capacity_bytes=region.capacity.safe_bytes,
        reason=reason if reason is not None else _format_region_reason(region),
    )


def analyze_image(image_bytes: bytes) -> ImageAnalysisReport:
    """Analyze image bytes and return an interface-compatible ImageAnalysisReport."""
    raw = _ensure_image_bytes(image_bytes)
    core_report = core_analyze_image(raw)

    total_area = sum(region.bounds.area for region in core_report.regions)
    edge_density = (
        round(
            sum(region.metrics.edge_density * region.bounds.area for region in core_report.regions)
            / float(total_area),
            4,
        )
        if total_area > 0
        else None
    )

    metadata = {
        **core_report.metadata.to_dict(),
        "overall_score": core_report.overall_score,
        "overall_tier": core_report.overall_tier,
        "recommended_capacity_bytes": core_report.recommended_capacity.safe_bytes,
        "safe_capacity_bytes": core_report.total_capacity.safe_bytes,
        "region_count": len(core_report.regions),
        "recommended_region_count": len(core_report.recommendations),
        "warnings": list(core_report.warnings),
        "scoring_notes": core_report.scoring_notes,
    }

    return ImageAnalysisReport(
        width=core_report.metadata.width,
        height=core_report.metadata.height,
        format=core_report.metadata.format,
        total_capacity_bytes=core_report.total_capacity.raw_bytes,
        texture_score=round(core_report.overall_score / 100.0, 4),
        edge_density=edge_density,
        metadata=metadata,
    )


def recommend_regions(
    image_bytes: bytes,
    payload_size_bytes: int | None = None,
    max_regions: int = 3,
) -> list[RegionRecommendation]:
    """Recommend ranked rectangular regions compatible with backend embedding workflows."""
    raw = _ensure_image_bytes(image_bytes)
    if max_regions <= 0:
        raise RegionValidationError(f"max_regions must be positive, got {max_regions}.")
    if payload_size_bytes is not None and payload_size_bytes <= 0:
        raise RegionValidationError(
            f"payload_size_bytes must be positive when provided, got {payload_size_bytes}."
        )

    if payload_size_bytes is None:
        core_report = core_analyze_image(raw, top_k=max_regions)
        return [
            _to_region_recommendation(rec.region, reason=rec.rationale)
            for rec in core_report.recommendations[:max_regions]
        ]

    # Size candidate regions so a single recommended rectangle can fit payload_size_bytes
    # under conservative 1-bpc RGB safe capacity.
    min_pixels = math.ceil((payload_size_bytes * 8) / (3 * _DEFAULT_SAFETY_FACTOR))
    target_side = math.ceil(math.sqrt(min_pixels))
    effective_region_size = max(_DEFAULT_REGION_SIZE, target_side)

    core_report = core_analyze_image(
        raw,
        region_size=effective_region_size,
        top_k=max_regions,
    )
    qualifying = [
        region
        for region in core_report.regions
        if region.score >= _DEFAULT_MIN_SUITABILITY_SCORE
        and region.capacity.safe_bytes >= payload_size_bytes
    ]
    return [_to_region_recommendation(region) for region in qualifying[:max_regions]]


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
) -> CoreImageAnalysisReport:
    """Analyze a candidate carrier image and return ranked region recommendations."""
    return core_analyze_image(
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


class DefaultImageAnalyzerAdapter:
    """Adapter implementing ``ImageAnalyzerPort`` using service-level image analysis functions."""

    def analyze_image(self, image_bytes: bytes) -> ImageAnalysisReport:
        """Analyze image characteristics and estimate total capacity."""
        return analyze_image(image_bytes)

    def recommend_regions(
        self,
        image_bytes: bytes,
        payload_size_bytes: int | None = None,
        max_regions: int = 3,
    ) -> list[RegionRecommendation]:
        """Recommend ranked rectangular regions suitable for LSB embedding."""
        return recommend_regions(
            image_bytes,
            payload_size_bytes=payload_size_bytes,
            max_regions=max_regions,
        )


def get_image_analyzer() -> ImageAnalyzerPort:
    """FastAPI dependency provider for the image analyzer port."""
    return DefaultImageAnalyzerAdapter()
