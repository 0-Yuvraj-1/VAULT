"""Typed immutable data structures for image loading, region scoring, and capacity analysis."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Literal

import numpy as np
from PIL import Image

SuitabilityTier = Literal["high", "medium", "low", "unsuitable"]


@dataclass(frozen=True, slots=True)
class ImageMetadata:
    """Metadata describing a loaded and normalized carrier image."""

    width: int
    height: int
    channels: int
    pixel_count: int
    format: str
    original_mode: str
    normalized_mode: str
    has_alpha: bool
    is_lossless: bool
    byte_size: int | None = None

    def to_dict(self) -> dict[str, Any]:
        """Convert metadata to a JSON-serializable dictionary."""
        return asdict(self)


@dataclass(frozen=True, slots=True)
class LoadedImage:
    """Validated and normalized carrier image paired with its uint8 pixel array."""

    image: Image.Image
    pixels: np.ndarray
    width: int
    height: int
    channels: int
    format: str
    original_mode: str
    normalized_mode: str
    has_alpha: bool
    is_lossless: bool
    byte_size: int | None = None

    @property
    def pixel_count(self) -> int:
        """Total number of pixels in the image."""
        return self.width * self.height

    def to_metadata(self) -> ImageMetadata:
        """Return lightweight serializable metadata without pixel buffers."""
        return ImageMetadata(
            width=self.width,
            height=self.height,
            channels=self.channels,
            pixel_count=self.pixel_count,
            format=self.format,
            original_mode=self.original_mode,
            normalized_mode=self.normalized_mode,
            has_alpha=self.has_alpha,
            is_lossless=self.is_lossless,
            byte_size=self.byte_size,
        )


@dataclass(frozen=True, slots=True)
class RegionBounds:
    """Axis-aligned rectangular bounds inside an image (origin at top-left)."""

    x: int
    y: int
    width: int
    height: int

    @property
    def x2(self) -> int:
        """Exclusive right x-coordinate."""
        return self.x + self.width

    @property
    def y2(self) -> int:
        """Exclusive bottom y-coordinate."""
        return self.y + self.height

    @property
    def area(self) -> int:
        """Area of the region in pixels."""
        return self.width * self.height

    def intersects(self, other: RegionBounds) -> bool:
        """Return True if this region overlaps with another region."""
        return not (
            self.x2 <= other.x
            or other.x2 <= self.x
            or self.y2 <= other.y
            or other.y2 <= self.y
        )

    def to_dict(self) -> dict[str, int]:
        """Convert region bounds to a JSON-serializable dictionary."""
        return {
            "x": self.x,
            "y": self.y,
            "width": self.width,
            "height": self.height,
        }


@dataclass(frozen=True, slots=True)
class RegionMetrics:
    """Deterministic signal-level metrics computed for an image region."""

    edge_density: float
    gradient_energy: float
    local_variance: float
    entropy: float
    clipped_ratio: float
    flat_ratio: float
    mean_luminance: float

    def to_dict(self) -> dict[str, float]:
        """Convert region metrics to a JSON-serializable dictionary."""
        return asdict(self)


@dataclass(frozen=True, slots=True)
class CapacityEstimate:
    """Estimated steganographic payload capacity for a region or whole image."""

    usable_pixels: int
    usable_channels: int
    bits_per_channel: int
    raw_bits: int
    raw_bytes: int
    safe_bits: int
    safe_bytes: int
    note: str

    def to_dict(self) -> dict[str, Any]:
        """Convert capacity estimate to a JSON-serializable dictionary."""
        return asdict(self)


@dataclass(frozen=True, slots=True)
class RegionAnalysis:
    """Complete deterministic analysis of a single spatial image region."""

    region_id: str
    row: int
    col: int
    bounds: RegionBounds
    score: float
    tier: SuitabilityTier
    metrics: RegionMetrics
    capacity: CapacityEstimate
    reasons: tuple[str, ...]
    rank: int | None = None

    def to_dict(self) -> dict[str, Any]:
        """Convert region analysis to a JSON-serializable dictionary."""
        return {
            "region_id": self.region_id,
            "row": self.row,
            "col": self.col,
            "bounds": self.bounds.to_dict(),
            "score": self.score,
            "tier": self.tier,
            "metrics": self.metrics.to_dict(),
            "capacity": self.capacity.to_dict(),
            "reasons": list(self.reasons),
            "rank": self.rank,
        }


@dataclass(frozen=True, slots=True)
class RankedRegionRecommendation:
    """Ranked candidate region recommendation with deterministic rationale."""

    rank: int
    region: RegionAnalysis
    rationale: str

    def to_dict(self) -> dict[str, Any]:
        """Convert recommendation to a JSON-serializable dictionary."""
        return {
            "rank": self.rank,
            "region": self.region.to_dict(),
            "rationale": self.rationale,
        }


@dataclass(frozen=True, slots=True)
class PayloadAllocationPlan:
    """Payload-aware selection of ranked regions sufficient for a target payload size.

    ``remaining_capacity_bytes`` reports unused safe capacity across qualifying regions
    not selected for this allocation.
    """

    payload_bytes: int
    bits_per_channel: int
    fits_in_recommended: bool
    fits_in_raw: bool
    selected_regions: tuple[RegionAnalysis, ...]
    total_selected_capacity_bytes: int
    remaining_capacity_bytes: int
    warnings: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        """Convert allocation plan to a JSON-serializable dictionary."""
        return {
            "payload_bytes": self.payload_bytes,
            "bits_per_channel": self.bits_per_channel,
            "fits_in_recommended": self.fits_in_recommended,
            "fits_in_raw": self.fits_in_raw,
            "selected_regions": [region.to_dict() for region in self.selected_regions],
            "total_selected_capacity_bytes": self.total_selected_capacity_bytes,
            "remaining_capacity_bytes": self.remaining_capacity_bytes,
            "warnings": list(self.warnings),
        }


@dataclass(frozen=True, slots=True)
class ManualRegionValidationResult:
    """Validation, scoring, and capacity assessment for a user-specified region."""

    is_valid: bool
    bounds: RegionBounds
    errors: tuple[str, ...]
    warnings: tuple[str, ...]
    region_analysis: RegionAnalysis | None = None
    capacity: CapacityEstimate | None = None
    fits_payload: bool | None = None
    relative_rank_among_grid: int | None = None
    total_grid_regions: int | None = None

    def to_dict(self) -> dict[str, Any]:
        """Convert manual validation result to a JSON-serializable dictionary."""
        return {
            "is_valid": self.is_valid,
            "bounds": self.bounds.to_dict(),
            "errors": list(self.errors),
            "warnings": list(self.warnings),
            "region_analysis": (
                self.region_analysis.to_dict() if self.region_analysis is not None else None
            ),
            "capacity": self.capacity.to_dict() if self.capacity is not None else None,
            "fits_payload": self.fits_payload,
            "relative_rank_among_grid": self.relative_rank_among_grid,
            "total_grid_regions": self.total_grid_regions,
        }


@dataclass(frozen=True, slots=True)
class ImageAnalysisReport:
    """Full deterministic image intelligence report for a candidate carrier image."""

    metadata: ImageMetadata
    overall_score: float
    overall_tier: SuitabilityTier
    total_capacity: CapacityEstimate
    recommended_capacity: CapacityEstimate
    regions: tuple[RegionAnalysis, ...]
    recommendations: tuple[RankedRegionRecommendation, ...]
    warnings: tuple[str, ...]
    scoring_notes: str

    def to_dict(self) -> dict[str, Any]:
        """Convert full analysis report to a JSON-serializable dictionary."""
        return {
            "metadata": self.metadata.to_dict(),
            "overall_score": self.overall_score,
            "overall_tier": self.overall_tier,
            "total_capacity": self.total_capacity.to_dict(),
            "recommended_capacity": self.recommended_capacity.to_dict(),
            "regions": [region.to_dict() for region in self.regions],
            "recommendations": [rec.to_dict() for rec in self.recommendations],
            "warnings": list(self.warnings),
            "scoring_notes": self.scoring_notes,
        }
