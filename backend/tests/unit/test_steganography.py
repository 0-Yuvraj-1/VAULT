"""Unit tests for adaptive LSB steganography on generated PNG images."""

from io import BytesIO

import numpy as np
import pytest
from PIL import Image

from vault.core.crypto import EmbeddingMode, RegionBox
from vault.core.steganography import load_png
from vault.exceptions import (
    CapacityExceededError,
    DecryptionError,
    InvalidPayloadError,
    InvalidRegionError,
    UnsupportedImageFormatError,
)
from vault.services import embed_message, extract_message


def _make_textured_png(width: int = 128, height: int = 128, mode: str = "RGB") -> bytes:
    """Generate a deterministic textured PNG image in memory."""
    rng = np.random.default_rng(seed=42)
    channels = 4 if mode == "RGBA" else 3
    arr = rng.integers(0, 256, size=(height, width, channels), dtype=np.uint8)
    if mode == "RGBA":
        arr[:, :, 3] = 200
    img = Image.fromarray(arr, mode=mode)
    buf = BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _make_jpeg_bytes(width: int = 64, height: int = 64) -> bytes:
    arr = np.zeros((height, width, 3), dtype=np.uint8)
    img = Image.fromarray(arr, mode="RGB")
    buf = BytesIO()
    img.save(buf, format="JPEG")
    return buf.getvalue()


def test_adaptive_embed_extract_round_trip() -> None:
    cover_png = _make_textured_png(128, 128, mode="RGB")
    secret = "VAULT adaptive LSB test payload 🚀"
    password = "my-secret-password"

    embed_res = embed_message(
        image_bytes=cover_png,
        message=secret,
        password=password,
        mode=EmbeddingMode.ADAPTIVE,
    )
    assert embed_res.width == 128
    assert embed_res.height == 128

    stego_loaded = load_png(embed_res.stego_png)
    assert (stego_loaded.width, stego_loaded.height) == (128, 128)

    extracted = extract_message(image_bytes=embed_res.stego_png, password=password)
    assert extracted.message == secret
    assert extracted.mode == EmbeddingMode.ADAPTIVE
    assert extracted.region is None


def test_rgba_preserves_alpha_channel() -> None:
    cover_png = _make_textured_png(100, 100, mode="RGBA")
    cover_arr = load_png(cover_png).pixels

    embed_res = embed_message(
        image_bytes=cover_png,
        message="Alpha channel must stay intact",
        password="pw",
        mode=EmbeddingMode.ADAPTIVE,
    )
    stego_arr = load_png(embed_res.stego_png).pixels
    assert np.array_equal(cover_arr[:, :, 3], stego_arr[:, :, 3])


def test_manual_region_embedding_preserves_outside_pixels() -> None:
    cover_png = _make_textured_png(128, 128, mode="RGB")
    cover_arr = load_png(cover_png).pixels
    region = RegionBox(x=16, y=24, width=64, height=64)

    embed_res = embed_message(
        image_bytes=cover_png,
        message="Hidden inside manual region",
        password="region-password",
        mode=EmbeddingMode.MANUAL_REGION,
        region=region,
    )
    stego_arr = load_png(embed_res.stego_png).pixels

    # Verify pixels outside the region are 100% untouched
    mask = np.ones((128, 128), dtype=bool)
    mask[region.y : region.y + region.height, region.x : region.x + region.width] = False
    assert np.array_equal(cover_arr[mask], stego_arr[mask])

    extracted = extract_message(
        image_bytes=embed_res.stego_png,
        password="region-password",
        region=region,
    )
    assert extracted.message == "Hidden inside manual region"
    assert extracted.mode == EmbeddingMode.MANUAL_REGION
    assert extracted.region == region


def test_capacity_exceeded_rejected() -> None:
    tiny_png = _make_textured_png(16, 16, mode="RGB")  # 16*16*3 // 8 = 96 bytes
    large_message = "A" * 200

    with pytest.raises(CapacityExceededError):
        embed_message(
            image_bytes=tiny_png,
            message=large_message,
            password="pw",
            mode=EmbeddingMode.ADAPTIVE,
        )


def test_out_of_bounds_region_rejected() -> None:
    cover_png = _make_textured_png(64, 64, mode="RGB")
    bad_region = RegionBox(x=40, y=40, width=32, height=32)

    with pytest.raises(InvalidRegionError):
        embed_message(
            image_bytes=cover_png,
            message="hello",
            password="pw",
            mode=EmbeddingMode.MANUAL_REGION,
            region=bad_region,
        )


def test_jpeg_image_rejected() -> None:
    jpeg_bytes = _make_jpeg_bytes()
    with pytest.raises(UnsupportedImageFormatError):
        embed_message(
            image_bytes=jpeg_bytes,
            message="hello",
            password="pw",
            mode=EmbeddingMode.ADAPTIVE,
        )


def test_corrupted_image_rejected() -> None:
    with pytest.raises(UnsupportedImageFormatError):
        extract_message(image_bytes=b"not-a-png-at-all", password="pw")


def test_clean_png_without_payload_rejected() -> None:
    clean_png = _make_textured_png(64, 64, mode="RGB")
    with pytest.raises(InvalidPayloadError):
        extract_message(image_bytes=clean_png, password="pw")


def test_wrong_password_on_extract_rejected() -> None:
    cover_png = _make_textured_png(128, 128, mode="RGB")
    embed_res = embed_message(
        image_bytes=cover_png,
        message="secret",
        password="correct",
        mode=EmbeddingMode.ADAPTIVE,
    )
    with pytest.raises(DecryptionError):
        extract_message(image_bytes=embed_res.stego_png, password="incorrect")
