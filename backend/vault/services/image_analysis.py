"""Adapter connecting VAULT services to the external image-analysis module."""

from vault.exceptions import ImageAnalysisUnavailableError
from vault.services.interfaces import (
    ImageAnalysisReport,
    ImageAnalyzerPort,
    RegionRecommendation,
)


class DefaultImageAnalyzerAdapter:
    """Delegates image analysis to `vault.core.imaging` when available.

    Raises `ImageAnalysisUnavailableError` if the independent image-analysis
    module has not been integrated yet, rather than returning synthetic results.
    """

    def analyze_image(self, image_bytes: bytes) -> ImageAnalysisReport:
        from vault.core import imaging

        analyzer_fn = getattr(imaging, "analyze_image", None)
        if analyzer_fn is None:
            raise ImageAnalysisUnavailableError(
                "Image analysis module (vault.core.imaging.analyze_image) is not yet integrated."
            )
        return analyzer_fn(image_bytes)

    def recommend_regions(
        self,
        image_bytes: bytes,
        payload_size_bytes: int | None = None,
        max_regions: int = 3,
    ) -> list[RegionRecommendation]:
        from vault.core import imaging

        recommend_fn = getattr(imaging, "recommend_regions", None)
        if recommend_fn is None:
            raise ImageAnalysisUnavailableError(
                "Region recommendation module (vault.core.imaging.recommend_regions) is not yet integrated."
            )
        return recommend_fn(
            image_bytes,
            payload_size_bytes=payload_size_bytes,
            max_regions=max_regions,
        )


def get_image_analyzer() -> ImageAnalyzerPort:
    """FastAPI dependency provider for the image analyzer port."""
    return DefaultImageAnalyzerAdapter()
