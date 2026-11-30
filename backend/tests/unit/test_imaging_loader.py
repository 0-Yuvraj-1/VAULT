"""Unit tests for image loading, format classification, normalization, and validation."""

from __future__ import annotations

from io import BytesIO
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from vault.core.imaging import (
    ImageLoadError,
    ImageValidationError,
    inspect_image_metadata,
    load_image,
)


def _encode_pil(image: Image.Image, fmt: str, **save_kwargs: object) -> bytes:
    buf = BytesIO()
    image.save(buf, format=fmt, **save_kwargs)
    return buf.getvalue()


def test_load_png_rgb_and_metadata() -> None:
    arr = np.full((64, 96, 3), 120, dtype=np.uint8)
    raw = _encode_pil(Image.fromarray(arr, mode="RGB"), "PNG")

    loaded = load_image(raw)
    assert loaded.width == 96
    assert loaded.height == 64
    assert loaded.channels == 3
    assert loaded.format == "PNG"
    assert loaded.original_mode == "RGB"
    assert loaded.normalized_mode == "RGB"
    assert loaded.has_alpha is False
    assert loaded.is_lossless is True
    assert loaded.byte_size == len(raw)

    meta = inspect_image_metadata(raw)
    assert meta.pixel_count == 96 * 64
    assert meta.to_dict()["format"] == "PNG"


def test_load_jpeg_marked_lossy() -> None:
    rng = np.random.default_rng(7)
    arr = rng.integers(30, 220, size=(64, 64, 3), dtype=np.uint8)
    raw = _encode_pil(Image.fromarray(arr, mode="RGB"), "JPEG", quality=90)

    loaded = load_image(raw)
    assert loaded.format == "JPEG"
    assert loaded.is_lossless is False
    assert loaded.normalized_mode == "RGB"


def test_load_webp_lossless_vs_lossy() -> None:
    rng = np.random.default_rng(11)
    arr = rng.integers(20, 230, size=(64, 64, 3), dtype=np.uint8)
    img = Image.fromarray(arr, mode="RGB")

    lossless_webp = _encode_pil(img, "WEBP", lossless=True)
    lossy_webp = _encode_pil(img, "WEBP", lossless=False, quality=80)

    assert load_image(lossless_webp).is_lossless is True
    assert load_image(lossy_webp).is_lossless is False


def test_load_rgba_and_palette_normalization() -> None:
    rgba_arr = np.full((32, 32, 4), 180, dtype=np.uint8)
    rgba_bytes = _encode_pil(Image.fromarray(rgba_arr, mode="RGBA"), "PNG")
    loaded_rgba = load_image(rgba_bytes)
    assert loaded_rgba.has_alpha is True
    assert loaded_rgba.normalized_mode == "RGBA"
    assert loaded_rgba.channels == 4

    gray_arr = np.full((32, 32), 90, dtype=np.uint8)
    palette_img = Image.fromarray(gray_arr, mode="L").convert("P")
    palette_bytes = _encode_pil(palette_img, "PNG")
    loaded_palette = load_image(palette_bytes)
    assert loaded_palette.original_mode == "P"
    assert loaded_palette.normalized_mode == "RGB"
    assert loaded_palette.channels == 3


def test_load_from_path_stream_and_ndarray(tmp_path: Path) -> None:
    arr = np.full((32, 40, 3), 100, dtype=np.uint8)
    img_path = tmp_path / "sample.png"
    Image.fromarray(arr, mode="RGB").save(img_path, format="PNG")

    from_path = load_image(img_path)
    assert from_path.width == 40
    assert from_path.height == 32

    with img_path.open("rb") as handle:
        from_stream = load_image(handle)
    assert from_stream.width == 40

    from_array = load_image(arr)
    assert from_array.format == "RAW"
    assert from_array.is_lossless is True
    assert from_array.channels == 3


def test_load_applies_exif_orientation() -> None:
    # Create a 40x20 image with EXIF Orientation=6 (rotate 90 CW -> 20x40).
    img = Image.new("RGB", (40, 20), color=(50, 120, 200))
    exif = Image.Exif()
    exif[274] = 6
    raw = _encode_pil(img, "JPEG", exif=exif.tobytes())

    loaded = load_image(raw)
    assert loaded.width == 20
    assert loaded.height == 40


def test_load_rejects_empty_corrupt_and_missing() -> None:
    with pytest.raises(ImageLoadError):
        load_image(b"")

    with pytest.raises(ImageLoadError):
        load_image(b"not-a-valid-image-payload")

    with pytest.raises(ImageLoadError):
        load_image(Path("does_not_exist_12345.png"))


def test_load_rejects_oversized_and_undersized_inputs() -> None:
    arr = np.full((64, 64, 3), 128, dtype=np.uint8)
    raw = _encode_pil(Image.fromarray(arr, mode="RGB"), "PNG")

    with pytest.raises(ImageValidationError):
        load_image(raw, max_bytes=10)

    with pytest.raises(ImageValidationError):
        load_image(raw, max_pixels=100)

    tiny = np.full((4, 4, 3), 128, dtype=np.uint8)
    tiny_raw = _encode_pil(Image.fromarray(tiny, mode="RGB"), "PNG")
    with pytest.raises(ImageValidationError):
        load_image(tiny_raw, min_dimension=8)

    with pytest.raises(ImageValidationError):
        load_image(np.zeros((16, 16, 3), dtype=np.float32))


def test_load_bmp_tiff_lossless_and_gif_lossy() -> None:
    rng = np.random.default_rng(21)
    arr = rng.integers(30, 220, size=(32, 32, 3), dtype=np.uint8)
    img = Image.fromarray(arr, mode="RGB")

    bmp_loaded = load_image(_encode_pil(img, "BMP"))
    assert bmp_loaded.format == "BMP"
    assert bmp_loaded.is_lossless is True

    tiff_loaded = load_image(_encode_pil(img, "TIFF"))
    assert tiff_loaded.format == "TIFF"
    assert tiff_loaded.is_lossless is True

    gif_loaded = load_image(_encode_pil(img, "GIF"))
    assert gif_loaded.format == "GIF"
    assert gif_loaded.is_lossless is False
    assert gif_loaded.normalized_mode == "RGB"


def test_load_palette_transparency_normalized_to_rgba() -> None:
    palette_img = Image.new("P", (24, 24), color=0)
    palette_img.info["transparency"] = 0
    raw = _encode_pil(palette_img, "PNG")

    loaded = load_image(raw)
    assert loaded.original_mode == "P"
    assert loaded.has_alpha is True
    assert loaded.normalized_mode == "RGBA"
    assert loaded.channels == 4


def test_load_rejects_high_bit_depth_modes() -> None:
    arr16 = np.full((16, 16), 1024, dtype=np.int32)
    img_i = Image.fromarray(arr16, mode="I")
    with pytest.raises(ImageValidationError, match="high-bit-depth"):
        load_image(img_i)

    img_f = Image.fromarray(np.zeros((16, 16), dtype=np.float32), mode="F")
    with pytest.raises(ImageValidationError, match="high-bit-depth"):
        load_image(img_f)


def test_load_does_not_mutate_global_max_image_pixels() -> None:
    sentinel = Image.MAX_IMAGE_PIXELS
    arr = np.full((32, 32, 3), 100, dtype=np.uint8)
    raw = _encode_pil(Image.fromarray(arr, mode="RGB"), "PNG")

    load_image(raw, max_pixels=2048)
    assert Image.MAX_IMAGE_PIXELS == sentinel

    with pytest.raises(ImageValidationError):
        load_image(raw, max_pixels=100)
    assert Image.MAX_IMAGE_PIXELS == sentinel
