"""Domain exceptions for the VAULT backend."""


class VaultError(Exception):
    """Base exception for all VAULT domain errors."""


class VaultCryptoError(VaultError):
    """Base exception for cryptographic failures."""


class EncryptionError(VaultCryptoError):
    """Raised when encryption cannot be completed safely."""


class DecryptionError(VaultCryptoError):
    """Raised when decryption or authentication fails."""


class InvalidPayloadError(VaultError):
    """Raised when a steganographic payload is malformed, corrupted, or unsupported."""


class UnsupportedImageFormatError(VaultError):
    """Raised when an image is not a valid lossless PNG."""


class CapacityExceededError(VaultError):
    """Raised when the payload does not fit in the target image or region."""


class InvalidRegionError(VaultError):
    """Raised when region coordinates are invalid or out of image bounds."""


class UploadTooLargeError(VaultError):
    """Raised when an uploaded file exceeds the configured size limit."""


class ImageAnalysisUnavailableError(VaultError):
    """Raised when the external image-analysis module is not connected."""
