"""Service interfaces for integrating the independent image-analysis module."""

from dataclasses import dataclass, field
from typing import Any, Protocol


@dataclass(frozen=True, slots=True)
class RegionRecommendation:
    """Recommended rectangular region returned by image analysis."""

    x: int
    y: int
    width: int
    height: int
    score: float
    capacity_bytes: int
    reason: str | None = None


@dataclass(frozen=True, slots=True)
class ImageAnalysisReport:
    """Structured image analysis summary produced by the imaging module."""

    width: int
    height: int
    format: str
    total_capacity_bytes: int
    texture_score: float | None = None
    edge_density: float | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


class ImageAnalyzerPort(Protocol):
    """Port for image analysis and intelligent region recommendation."""

    def analyze_image(self, image_bytes: bytes) -> ImageAnalysisReport:
        """Analyze image characteristics and estimate total capacity."""
        ...

    def recommend_regions(
        self,
        image_bytes: bytes,
        payload_size_bytes: int | None = None,
        max_regions: int = 3,
    ) -> list[RegionRecommendation]:
        """Recommend ranked rectangular regions suitable for LSB embedding."""
        ...
