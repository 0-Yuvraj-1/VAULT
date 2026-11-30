"""Domain exceptions for the VAULT image intelligence engine."""


class ImagingError(Exception):
    """Base exception for all imaging loading, validation, and analysis errors."""


class ImageLoadError(ImagingError):
    """Raised when an image cannot be decoded, opened, or read safely."""


class ImageValidationError(ImagingError):
    """Raised when a decoded image violates size, dimension, or mode constraints."""


class RegionValidationError(ImagingError):
    """Raised when region parameters or coordinates are invalid."""
