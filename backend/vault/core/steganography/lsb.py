"""Adaptive LSB steganography embedding and extraction for PNG images."""

from dataclasses import dataclass

import numpy as np

from vault.core.crypto.payload import (
    HEADER_SIZE,
    EmbeddingMode,
    RegionBox,
    SerializedPayload,
    deserialize_payload,
    parse_header,
)
from vault.core.steganography.png_io import LoadedPNG, load_png, save_png
from vault.exceptions import (
    CapacityExceededError,
    InvalidPayloadError,
    InvalidRegionError,
)


@dataclass(frozen=True, slots=True)
class EmbedResult:
    """Output of a steganographic embedding operation."""

    stego_png: bytes
    width: int
    height: int
    capacity_bytes: int
    used_bytes: int
    mode: EmbeddingMode
    region: RegionBox | None


def validate_region_bounds(region: RegionBox, image_width: int, image_height: int) -> None:
    """Validate that a rectangular region lies completely within image bounds."""
    if region.x < 0 or region.y < 0 or region.width <= 0 or region.height <= 0:
        raise InvalidRegionError(
            "Region coordinates must have non-negative origin and positive width and height."
        )
    if region.x + region.width > image_width or region.y + region.height > image_height:
        raise InvalidRegionError(
            f"Region ({region.x}, {region.y}, {region.width}x{region.height}) "
            f"exceeds image bounds ({image_width}x{image_height})."
        )


def compute_capacity_bytes(width: int, height: int) -> int:
    """Compute raw LSB capacity in bytes using 1 bit per RGB channel (3 bits/pixel)."""
    return (width * height * 3) // 8


def _compute_adaptive_pixel_order(rgb_pixels: np.ndarray) -> np.ndarray:
    """Return a deterministic flat pixel index ordering for adaptive LSB embedding.

    Computes local texture/gradient complexity strictly on the 7 MSBs (`pixel & 0xFE`)
    so that embedding into the LSB never alters the computed ordering.
    Pixels are ordered from highest complexity to lowest, with deterministic
    row-major tie-breaking.
    """
    height, width, _ = rgb_pixels.shape
    msb = (rgb_pixels[:, :, :3] & 0xFE).astype(np.int32)
    scores = np.zeros((height, width), dtype=np.int64)

    if width > 1:
        dx = np.abs(msb[:, 1:, :] - msb[:, :-1, :]).sum(axis=2)
        scores[:, :-1] += dx
        scores[:, 1:] += dx

    if height > 1:
        dy = np.abs(msb[1:, :, :] - msb[:-1, :, :]).sum(axis=2)
        scores[:-1, :] += dy
        scores[1:, :] += dy

    ys, xs = np.indices((height, width), dtype=np.int64)
    # lexsort sorts by last key primary; negate scores for descending complexity,
    # then ascending y, then ascending x for deterministic tie-breaking.
    order = np.lexsort((xs.ravel(), ys.ravel(), -scores.ravel()))
    return order


def _resolve_target_region(loaded: LoadedPNG, region: RegionBox | None) -> RegionBox:
    """Return the active pixel region (explicit region or full image)."""
    if region is None:
        return RegionBox(x=0, y=0, width=loaded.width, height=loaded.height)
    validate_region_bounds(region, loaded.width, loaded.height)
    return region


def embed_payload_into_png(
    image_bytes: bytes,
    payload_bytes: bytes,
    mode: EmbeddingMode,
    region: RegionBox | None = None,
) -> EmbedResult:
    """Embed a serialized VAULT payload into a PNG image using adaptive LSB."""
    loaded = load_png(image_bytes)
    if mode in (EmbeddingMode.MANUAL_REGION, EmbeddingMode.RECOMMENDED_REGION):
        if region is None:
            raise InvalidRegionError("Region coordinates are required for region embedding mode.")
        target = _resolve_target_region(loaded, region)
    else:
        target = _resolve_target_region(loaded, None)

    capacity_bytes = compute_capacity_bytes(target.width, target.height)
    required_bytes = len(payload_bytes)
    if required_bytes > capacity_bytes:
        raise CapacityExceededError(
            f"Payload requires {required_bytes} bytes, but target capacity is {capacity_bytes} bytes."
        )

    pixels = loaded.pixels.copy()
    sub_rgb = pixels[
        target.y : target.y + target.height,
        target.x : target.x + target.width,
        :3,
    ]
    pixel_order = _compute_adaptive_pixel_order(sub_rgb)

    payload_bits = np.unpackbits(np.frombuffer(payload_bytes, dtype=np.uint8), bitorder="big")
    num_bits = payload_bits.size

    num_pixels_needed = (num_bits + 2) // 3
    selected_pixels = pixel_order[:num_pixels_needed]
    rows, cols = np.divmod(selected_pixels, target.width)

    selected_channels = sub_rgb[rows, cols, :].reshape(-1).copy()
    selected_channels[:num_bits] = (selected_channels[:num_bits] & 0xFE) | payload_bits
    sub_rgb[rows, cols, :] = selected_channels.reshape(-1, 3)

    stego_png = save_png(pixels)
    return EmbedResult(
        stego_png=stego_png,
        width=loaded.width,
        height=loaded.height,
        capacity_bytes=capacity_bytes,
        used_bytes=required_bytes,
        mode=mode,
        region=region if mode != EmbeddingMode.ADAPTIVE else None,
    )


def extract_payload_from_png(
    image_bytes: bytes,
    region: RegionBox | None = None,
) -> SerializedPayload:
    """Extract and validate a serialized VAULT payload from a PNG image."""
    loaded = load_png(image_bytes)
    target = _resolve_target_region(loaded, region)

    capacity_bytes = compute_capacity_bytes(target.width, target.height)
    if capacity_bytes < HEADER_SIZE:
        raise InvalidPayloadError("Image or region is too small to contain a VAULT payload header.")

    sub_rgb = loaded.pixels[
        target.y : target.y + target.height,
        target.x : target.x + target.width,
        :3,
    ]
    pixel_order = _compute_adaptive_pixel_order(sub_rgb)

    header_bits_count = HEADER_SIZE * 8
    header_pixels_needed = (header_bits_count + 2) // 3
    h_rows, h_cols = np.divmod(pixel_order[:header_pixels_needed], target.width)
    header_channels = sub_rgb[h_rows, h_cols, :].reshape(-1)
    header_bits = header_channels[:header_bits_count] & 0x01
    header_bytes = np.packbits(header_bits, bitorder="big").tobytes()

    header = parse_header(header_bytes)
    total_bytes = HEADER_SIZE + header.ciphertext_length
    if total_bytes > capacity_bytes:
        raise InvalidPayloadError(
            "Embedded payload length exceeds available image or region capacity."
        )

    total_bits_count = total_bytes * 8
    total_pixels_needed = (total_bits_count + 2) // 3
    a_rows, a_cols = np.divmod(pixel_order[:total_pixels_needed], target.width)
    all_channels = sub_rgb[a_rows, a_cols, :].reshape(-1)
    all_bits = all_channels[:total_bits_count] & 0x01
    raw_payload = np.packbits(all_bits, bitorder="big").tobytes()

    return deserialize_payload(raw_payload)
