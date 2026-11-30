"""Safe image loading, validation, format detection, and RGB/RGBA normalization."""

from __future__ import annotations

from io import BytesIO
from pathlib import Path
from typing import BinaryIO

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

from vault.core.imaging.exceptions import ImageLoadError, ImageValidationError
from vault.core.imaging.models import ImageMetadata, LoadedImage

ImageSource = bytes | bytearray | memoryview | BinaryIO | str | Path | Image.Image | np.ndarray

DEFAULT_MAX_IMAGE_BYTES = 50 * 1024 * 1024  # 50 MiB
DEFAULT_MAX_IMAGE_PIXELS = 40_000_000  # 40 megapixels
DEFAULT_MIN_DIMENSION = 8

SUPPORTED_FORMATS: frozenset[str] = frozenset(
    {"PNG", "BMP", "TIFF", "WEBP", "JPEG", "GIF", "PPM", "TGA"}
)
ALWAYS_LOSSLESS_FORMATS: frozenset[str] = frozenset({"PNG", "BMP", "TIFF", "PPM", "TGA"})


def _detect_webp_lossless(raw_bytes: bytes | None, image: Image.Image) -> bool:
    """Detect whether a WebP image uses lossless encoding (VP8L)."""
    if raw_bytes is not None and len(raw_bytes) >= 16 and raw_bytes[:4] == b"RIFF":
        return b"VP8L" in raw_bytes[:64]
    return bool(image.info.get("lossless", False))


def _is_format_lossless(fmt: str, raw_bytes: bytes | None, image: Image.Image) -> bool:
    """Classify whether the carrier image format is lossless."""
    upper = fmt.upper()
    if upper in ALWAYS_LOSSLESS_FORMATS:
        return True
    if upper == "WEBP":
        return _detect_webp_lossless(raw_bytes, image)
    return upper == "RAW"


def _has_alpha_channel(image: Image.Image) -> bool:
    """Return True if the image carries an alpha channel or palette transparency."""
    if image.mode in {"RGBA", "LA", "PA"}:
        return True
    return image.mode == "P" and "transparency" in image.info


def _validate_dimensions(
    width: int,
    height: int,
    *,
    min_dimension: int,
    max_pixels: int,
) -> None:
    """Validate image width, height, and total pixel budget."""
    if width < min_dimension or height < min_dimension:
        raise ImageValidationError(
            f"Image dimensions {width}x{height} are smaller than minimum "
            f"{min_dimension}x{min_dimension}."
        )
    pixel_count = width * height
    if pixel_count > max_pixels:
        raise ImageValidationError(
            f"Image pixel count ({pixel_count}) exceeds maximum allowed ({max_pixels})."
        )


def _load_from_ndarray(
    array: np.ndarray,
    *,
    min_dimension: int,
    max_pixels: int,
) -> LoadedImage:
    """Validate and normalize an in-memory NumPy pixel array."""
    if array.dtype != np.uint8:
        raise ImageValidationError(
            f"NumPy image array must have dtype uint8, got {array.dtype}."
        )
    if array.ndim == 2:
        height, width = array.shape
        _validate_dimensions(width, height, min_dimension=min_dimension, max_pixels=max_pixels)
        pil_img = Image.fromarray(array, mode="L").convert("RGB")
        pixels = np.ascontiguousarray(np.asarray(pil_img, dtype=np.uint8))
        return LoadedImage(
            image=pil_img,
            pixels=pixels,
            width=width,
            height=height,
            channels=3,
            format="RAW",
            original_mode="L",
            normalized_mode="RGB",
            has_alpha=False,
            is_lossless=True,
            byte_size=int(array.nbytes),
        )
    if array.ndim == 3 and array.shape[2] in {1, 3, 4}:
        height, width, channels = array.shape
        _validate_dimensions(width, height, min_dimension=min_dimension, max_pixels=max_pixels)
        if channels == 1:
            pil_img = Image.fromarray(array[:, :, 0], mode="L").convert("RGB")
            original_mode = "L"
            normalized_mode = "RGB"
            has_alpha = False
        elif channels == 3:
            pil_img = Image.fromarray(array, mode="RGB")
            original_mode = "RGB"
            normalized_mode = "RGB"
            has_alpha = False
        else:
            pil_img = Image.fromarray(array, mode="RGBA")
            original_mode = "RGBA"
            normalized_mode = "RGBA"
            has_alpha = True
        pixels = np.ascontiguousarray(np.asarray(pil_img, dtype=np.uint8))
        return LoadedImage(
            image=pil_img,
            pixels=pixels,
            width=width,
            height=height,
            channels=pixels.shape[2],
            format="RAW",
            original_mode=original_mode,
            normalized_mode=normalized_mode,
            has_alpha=has_alpha,
            is_lossless=True,
            byte_size=int(array.nbytes),
        )
    raise ImageValidationError(
        "NumPy image array must have shape (H, W) or (H, W, C) with C in {1, 3, 4}."
    )


def _read_raw_bytes(
    source: bytes | bytearray | memoryview | BinaryIO | str | Path,
    *,
    max_bytes: int,
) -> bytes:
    """Read raw image bytes from bytes-like objects, file paths, or streams."""
    if isinstance(source, (bytes, bytearray, memoryview)):
        raw = bytes(source)
    elif isinstance(source, (str, Path)):
        path = Path(source)
        if not path.is_file():
            raise ImageLoadError(f"Image file does not exist: {path}")
        size = path.stat().st_size
        if size > max_bytes:
            raise ImageValidationError(
                f"Image byte size ({size}) exceeds maximum allowed ({max_bytes})."
            )
        raw = path.read_bytes()
    elif hasattr(source, "read"):
        raw = source.read(max_bytes + 1)
        if not isinstance(raw, (bytes, bytearray)):
            raise ImageLoadError("Binary stream did not return bytes.")
        raw = bytes(raw)
    else:
        raise ImageLoadError(f"Unsupported image source type: {type(source).__name__}")

    if not raw:
        raise ImageLoadError("Image input is empty.")
    if len(raw) > max_bytes:
        raise ImageValidationError(
            f"Image byte size ({len(raw)}) exceeds maximum allowed ({max_bytes})."
        )
    return raw


def _normalize_pil_image(
    pil_image: Image.Image,
    *,
    raw_bytes: bytes | None,
    min_dimension: int,
    max_pixels: int,
) -> LoadedImage:
    """Validate and normalize an opened PIL Image into RGB or RGBA uint8 format."""
    original_format = (pil_image.format or "RAW").upper()
    if original_format != "RAW" and original_format not in SUPPORTED_FORMATS:
        raise ImageValidationError(f"Unsupported image format: {original_format}")

    original_mode = pil_image.mode
    if original_mode.startswith("I") or original_mode == "F" or ";16" in original_mode:
        raise ImageValidationError(
            f"Unsupported high-bit-depth or floating-point image mode '{original_mode}'; "
            "provide an 8-bit image."
        )
    _validate_dimensions(
        pil_image.width,
        pil_image.height,
        min_dimension=min_dimension,
        max_pixels=max_pixels,
    )

    # Decode pixel buffer safely before orientation and mode normalization.
    try:
        pil_image.load()
        transposed = ImageOps.exif_transpose(pil_image)
    except Exception as exc:
        raise ImageLoadError(f"Failed to decode image pixel data: {exc}") from exc

    _validate_dimensions(
        transposed.width,
        transposed.height,
        min_dimension=min_dimension,
        max_pixels=max_pixels,
    )

    has_alpha = _has_alpha_channel(transposed)
    normalized_mode = "RGBA" if has_alpha else "RGB"
    normalized_image = (
        transposed if transposed.mode == normalized_mode else transposed.convert(normalized_mode)
    )
    pixels = np.ascontiguousarray(np.asarray(normalized_image, dtype=np.uint8))

    is_lossless = _is_format_lossless(original_format, raw_bytes, pil_image)
    byte_size = len(raw_bytes) if raw_bytes is not None else None

    return LoadedImage(
        image=normalized_image,
        pixels=pixels,
        width=normalized_image.width,
        height=normalized_image.height,
        channels=pixels.shape[2],
        format=original_format,
        original_mode=original_mode,
        normalized_mode=normalized_mode,
        has_alpha=has_alpha,
        is_lossless=is_lossless,
        byte_size=byte_size,
    )


def load_image(
    source: ImageSource,
    *,
    max_bytes: int = DEFAULT_MAX_IMAGE_BYTES,
    max_pixels: int = DEFAULT_MAX_IMAGE_PIXELS,
    min_dimension: int = DEFAULT_MIN_DIMENSION,
) -> LoadedImage:
    """Load, validate, and normalize an image from bytes, path, stream, PIL Image, or ndarray.

    Args:
        source: Image bytes, binary stream, filesystem path, PIL Image, or uint8 ndarray.
        max_bytes: Maximum allowed encoded byte length for byte/file/stream sources.
        max_pixels: Maximum allowed pixel count (width * height) to prevent decompression bombs.
        min_dimension: Minimum required width and height in pixels.

    Returns:
        A ``LoadedImage`` containing normalized ``RGB`` or ``RGBA`` uint8 data and metadata.

    Raises:
        ImageLoadError: If the source cannot be read or decoded as an image.
        ImageValidationError: If size, pixel count, dimension, or format constraints fail.
    """
    if isinstance(source, LoadedImage):
        _validate_dimensions(
            source.width,
            source.height,
            min_dimension=min_dimension,
            max_pixels=max_pixels,
        )
        return source

    if isinstance(source, np.ndarray):
        return _load_from_ndarray(source, min_dimension=min_dimension, max_pixels=max_pixels)

    if isinstance(source, Image.Image):
        return _normalize_pil_image(
            source,
            raw_bytes=None,
            min_dimension=min_dimension,
            max_pixels=max_pixels,
        )

    raw_bytes = _read_raw_bytes(source, max_bytes=max_bytes)

    try:
        with Image.open(BytesIO(raw_bytes)) as opened:
            return _normalize_pil_image(
                opened,
                raw_bytes=raw_bytes,
                min_dimension=min_dimension,
                max_pixels=max_pixels,
            )
    except ImageValidationError:
        raise
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as exc:
        if isinstance(exc, Image.DecompressionBombError):
            raise ImageValidationError(
                f"Image exceeds maximum pixel limit ({max_pixels})."
            ) from exc
        raise ImageLoadError(f"Could not decode image: {exc}") from exc


def inspect_image_metadata(
    source: ImageSource,
    *,
    max_bytes: int = DEFAULT_MAX_IMAGE_BYTES,
    max_pixels: int = DEFAULT_MAX_IMAGE_PIXELS,
    min_dimension: int = DEFAULT_MIN_DIMENSION,
) -> ImageMetadata:
    """Load an image and return lightweight serializable metadata."""
    return load_image(
        source,
        max_bytes=max_bytes,
        max_pixels=max_pixels,
        min_dimension=min_dimension,
    ).to_metadata()
