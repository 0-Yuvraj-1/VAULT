"""Lossless PNG loading and saving helpers for steganography."""

from dataclasses import dataclass
from io import BytesIO

import numpy as np
from PIL import Image, UnidentifiedImageError

from vault.exceptions import UnsupportedImageFormatError


@dataclass(frozen=True, slots=True)
class LoadedPNG:
    """In-memory representation of a validated PNG image."""

    pixels: np.ndarray  # shape (H, W, 3) or (H, W, 4), dtype uint8
    width: int
    height: int
    has_alpha: bool


def load_png(image_bytes: bytes) -> LoadedPNG:
    """Load and validate a lossless PNG image from raw bytes.

    Rejects non-PNG formats (including JPEG) to prevent lossy compression
    from destroying LSB-embedded data.
    """
    if not image_bytes:
        raise UnsupportedImageFormatError("Image data is empty.")

    try:
        with Image.open(BytesIO(image_bytes)) as img:
            if img.format != "PNG":
                raise UnsupportedImageFormatError(
                    f"Unsupported image format '{img.format}'. Only lossless PNG images are supported."
                )

            has_alpha = img.mode in ("RGBA", "LA") or (
                img.mode == "P" and "transparency" in img.info
            )
            target_mode = "RGBA" if has_alpha else "RGB"
            converted = img.convert(target_mode) if img.mode != target_mode else img
            pixels = np.array(converted, dtype=np.uint8, copy=True)
    except UnsupportedImageFormatError:
        raise
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise UnsupportedImageFormatError("Invalid or corrupted PNG image.") from exc

    height, width = pixels.shape[:2]
    return LoadedPNG(pixels=pixels, width=width, height=height, has_alpha=has_alpha)


def save_png(pixels: np.ndarray) -> bytes:
    """Encode a uint8 RGB/RGBA NumPy array into lossless PNG bytes."""
    mode = "RGBA" if pixels.shape[2] == 4 else "RGB"
    image = Image.fromarray(pixels, mode=mode)
    buffer = BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()
