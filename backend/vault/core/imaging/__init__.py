"""Public interface for the VAULT Image Intelligence Engine."""

from vault.core.imaging.analyzer import (
    analyze_image,
    analyze_region,
    partition_image_regions,
    plan_payload_regions,
    recommend_regions,
    score_and_rank_regions,
    validate_manual_region,
    validate_manual_regions,
)
from vault.core.imaging.capacity import (
    estimate_image_capacity,
    estimate_region_capacity,
    resolve_usable_channels,
)
from vault.core.imaging.exceptions import (
    ImageLoadError,
    ImageValidationError,
    ImagingError,
    RegionValidationError,
)
from vault.core.imaging.loader import (
    DEFAULT_MAX_IMAGE_BYTES,
    DEFAULT_MAX_IMAGE_PIXELS,
    DEFAULT_MIN_DIMENSION,
    ImageSource,
    inspect_image_metadata,
    load_image,
)
from vault.core.imaging.models import (
    CapacityEstimate,
    ImageAnalysisReport,
    ImageMetadata,
    LoadedImage,
    ManualRegionValidationResult,
    PayloadAllocationPlan,
    RankedRegionRecommendation,
    RegionAnalysis,
    RegionBounds,
    RegionMetrics,
    SuitabilityTier,
)
from vault.core.imaging.scoring import (
    SCORING_NOTES,
    classify_suitability_tier,
    compute_region_metrics,
    score_region_metrics,
)

__all__ = [
    "DEFAULT_MAX_IMAGE_BYTES",
    "DEFAULT_MAX_IMAGE_PIXELS",
    "DEFAULT_MIN_DIMENSION",
    "SCORING_NOTES",
    "CapacityEstimate",
    "ImageAnalysisReport",
    "ImageLoadError",
    "ImageMetadata",
    "ImageSource",
    "ImageValidationError",
    "ImagingError",
    "LoadedImage",
    "ManualRegionValidationResult",
    "PayloadAllocationPlan",
    "RankedRegionRecommendation",
    "RegionAnalysis",
    "RegionBounds",
    "RegionMetrics",
    "RegionValidationError",
    "SuitabilityTier",
    "analyze_image",
    "analyze_region",
    "classify_suitability_tier",
    "compute_region_metrics",
    "estimate_image_capacity",
    "estimate_region_capacity",
    "inspect_image_metadata",
    "load_image",
    "partition_image_regions",
    "plan_payload_regions",
    "recommend_regions",
    "resolve_usable_channels",
    "score_and_rank_regions",
    "score_region_metrics",
    "validate_manual_region",
    "validate_manual_regions",
]
