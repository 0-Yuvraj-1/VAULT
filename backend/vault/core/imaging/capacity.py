"""Deterministic steganographic payload capacity estimation for images and regions."""

from __future__ import annotations

from collections.abc import Sequence

from vault.core.imaging.exceptions import RegionValidationError
from vault.core.imaging.models import CapacityEstimate, LoadedImage, RegionAnalysis

DEFAULT_BITS_PER_CHANNEL = 1
DEFAULT_MIN_SUITABILITY_SCORE = 25.0
DEFAULT_SAFETY_FACTOR = 0.85


def _validate_capacity_params(
    bits_per_channel: int,
    safety_factor: float,
) -> None:
    """Validate capacity estimation parameters."""
    if not 1 <= bits_per_channel <= 4:
        raise RegionValidationError(
            f"bits_per_channel must be between 1 and 4, got {bits_per_channel}."
        )
    if not 0.0 < safety_factor <= 1.0:
        raise RegionValidationError(
            f"safety_factor must be in (0.0, 1.0], got {safety_factor}."
        )


def resolve_usable_channels(channels: int, *, include_alpha: bool = False) -> int:
    """Determine how many color channels are usable for capacity accounting."""
    if channels <= 0:
        raise RegionValidationError(f"channels must be positive, got {channels}.")
    if channels == 4 and not include_alpha:
        return 3
    return min(channels, 4)


def estimate_region_capacity(
    width: int,
    height: int,
    channels: int,
    *,
    bits_per_channel: int = DEFAULT_BITS_PER_CHANNEL,
    include_alpha: bool = False,
    suitability_score: float | None = None,
    min_suitability_score: float = DEFAULT_MIN_SUITABILITY_SCORE,
    safety_factor: float = DEFAULT_SAFETY_FACTOR,
) -> CapacityEstimate:
    """Estimate raw and conservative usable capacity for a rectangular region.

    Args:
        width: Region width in pixels.
        height: Region height in pixels.
        channels: Number of channels in the normalized image (3 for RGB, 4 for RGBA).
        bits_per_channel: Candidate LSB bit-depth per usable channel (1..4).
        include_alpha: Whether an alpha channel (if present) is counted toward capacity.
        suitability_score: Optional region score; regions below ``min_suitability_score``
            receive zero ``safe_bits`` / ``safe_bytes``.
        min_suitability_score: Minimum region score required for recommended safe capacity.
        safety_factor: Conservative multiplier (0..1] reserving headroom for payload framing
            and avoiding full LSB saturation.
    """
    _validate_capacity_params(bits_per_channel, safety_factor)
    if width <= 0 or height <= 0:
        raise RegionValidationError(f"Region dimensions must be positive, got {width}x{height}.")

    usable_pixels = width * height
    usable_channels = resolve_usable_channels(channels, include_alpha=include_alpha)
    raw_bits = usable_pixels * usable_channels * bits_per_channel
    raw_bytes = raw_bits // 8

    if suitability_score is not None and suitability_score < min_suitability_score:
        safe_bits = 0
        safe_bytes = 0
        note = (
            f"Region score {suitability_score:.2f} is below minimum threshold "
            f"{min_suitability_score:.2f}; excluded from safe capacity."
        )
    else:
        safe_bits = int(raw_bits * safety_factor)
        safe_bytes = safe_bits // 8
        note = (
            f"Estimated at {bits_per_channel} bit(s) across {usable_channels} channel(s) "
            f"with {int(safety_factor * 100)}% conservative headroom; excludes crypto/header framing."
        )

    return CapacityEstimate(
        usable_pixels=usable_pixels,
        usable_channels=usable_channels,
        bits_per_channel=bits_per_channel,
        raw_bits=raw_bits,
        raw_bytes=raw_bytes,
        safe_bits=safe_bits,
        safe_bytes=safe_bytes,
        note=note,
    )


def estimate_image_capacity(
    loaded_image: LoadedImage,
    regions: Sequence[RegionAnalysis] | None = None,
    *,
    bits_per_channel: int = DEFAULT_BITS_PER_CHANNEL,
    include_alpha: bool = False,
    min_suitability_score: float = DEFAULT_MIN_SUITABILITY_SCORE,
    safety_factor: float = DEFAULT_SAFETY_FACTOR,
) -> tuple[CapacityEstimate, CapacityEstimate]:
    """Estimate whole-image raw capacity and region-filtered recommended capacity.

    Returns:
        A tuple ``(total_capacity, recommended_capacity)``.
    """
    _validate_capacity_params(bits_per_channel, safety_factor)
    usable_channels = resolve_usable_channels(loaded_image.channels, include_alpha=include_alpha)

    total_raw_bits = loaded_image.pixel_count * usable_channels * bits_per_channel
    total_raw_bytes = total_raw_bits // 8
    total_safe_bits = int(total_raw_bits * safety_factor)
    total_safe_bytes = total_safe_bits // 8

    total_capacity = CapacityEstimate(
        usable_pixels=loaded_image.pixel_count,
        usable_channels=usable_channels,
        bits_per_channel=bits_per_channel,
        raw_bits=total_raw_bits,
        raw_bytes=total_raw_bytes,
        safe_bits=total_safe_bits,
        safe_bytes=total_safe_bytes,
        note=(
            f"Whole-image theoretical capacity at {bits_per_channel} bpc across "
            f"{usable_channels} channel(s); subtract encryption and framing overhead."
        ),
    )

    if regions is None:
        return total_capacity, total_capacity

    qualifying = [region for region in regions if region.score >= min_suitability_score]
    rec_pixels = sum(region.bounds.area for region in qualifying)
    rec_raw_bits = sum(region.capacity.raw_bits for region in qualifying)
    rec_raw_bytes = sum(region.capacity.raw_bytes for region in qualifying)
    rec_safe_bits = sum(region.capacity.safe_bits for region in qualifying)
    rec_safe_bytes = sum(region.capacity.safe_bytes for region in qualifying)

    recommended_capacity = CapacityEstimate(
        usable_pixels=rec_pixels,
        usable_channels=usable_channels,
        bits_per_channel=bits_per_channel,
        raw_bits=rec_raw_bits,
        raw_bytes=rec_raw_bytes,
        safe_bits=rec_safe_bits,
        safe_bytes=rec_safe_bytes,
        note=(
            f"Aggregated across {len(qualifying)}/{len(regions)} region(s) scoring >= "
            f"{min_suitability_score:.2f} with {int(safety_factor * 100)}% conservative headroom."
        ),
    )
    return total_capacity, recommended_capacity
