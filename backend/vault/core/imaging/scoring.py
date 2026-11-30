"""Deterministic spatial signal scoring and suitability classification for image regions.

Scoring Methodology & Limitations:
    Each region is evaluated purely deterministically from RGB luminance statistics
    computed with NumPy:
    1. Sobel-like 3x3 gradient magnitude -> ``gradient_energy`` and ``edge_density``.
    2. Local 3x3 patch standard deviation -> ``local_variance``.
    3. 256-bin luminance Shannon entropy -> ``entropy``.
    4. Near-black / near-white channel extremes -> ``clipped_ratio`` penalty.
    5. Near-zero-gradient fraction -> ``flat_ratio`` penalty.

    Limitations:
    - This is a deterministic signal heuristic, NOT a trained AI/ML steganalysis model.
    - A high suitability score indicates spatial complexity where small LSB perturbations
      are less visually conspicuous, but it does NOT guarantee statistical undetectability
      or resistance to lossy recompression (e.g., JPEG), resizing, or platform transcoding.
"""

from __future__ import annotations

import numpy as np

from vault.core.imaging.models import RegionMetrics, SuitabilityTier

SCORING_NOTES = (
    "Scores (0-100) are computed deterministically from local luminance gradient energy, "
    "edge density, 3x3 patch variance, Shannon entropy, and penalties for flat or "
    "clipped/saturated pixels. This is an explainable signal-processing heuristic, not a "
    "trained AI model, and does not guarantee undetectable embedding or survival under "
    "lossy compression."
)

_GRADIENT_NORM = 45.0
_EDGE_THRESHOLD = 15.0
_FLAT_GRADIENT_THRESHOLD = 3.0
_LOCAL_STD_NORM = 30.0
_LOW_CLIP_BOUND = 2
_HIGH_CLIP_BOUND = 253

_WEIGHT_GRADIENT = 0.30
_WEIGHT_VARIANCE = 0.25
_WEIGHT_ENTROPY = 0.25
_WEIGHT_EDGE = 0.20
_PENALTY_FLAT = 0.30
_PENALTY_CLIPPED = 0.35


def _compute_luminance(rgb_pixels: np.ndarray) -> np.ndarray:
    """Compute ITU-R BT.601 luminance from RGB channels as float64."""
    rgb = rgb_pixels[:, :, :3].astype(np.float64, copy=False)
    return 0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]


def _sobel_gradient_magnitude(luminance: np.ndarray) -> np.ndarray:
    """Compute normalized 3x3 Sobel gradient magnitude on a 2D luminance array."""
    padded = np.pad(luminance, pad_width=1, mode="edge")
    tl = padded[:-2, :-2]
    tc = padded[:-2, 1:-1]
    tr = padded[:-2, 2:]
    ml = padded[1:-1, :-2]
    mr = padded[1:-1, 2:]
    bl = padded[2:, :-2]
    bc = padded[2:, 1:-1]
    br = padded[2:, 2:]

    gx = (tr + 2.0 * mr + br) - (tl + 2.0 * ml + bl)
    gy = (bl + 2.0 * bc + br) - (tl + 2.0 * tc + tr)
    return np.hypot(gx, gy) / 4.0


def _local_patch_std(luminance: np.ndarray) -> np.ndarray:
    """Compute 3x3 local standard deviation across a 2D luminance array."""
    padded = np.pad(luminance, pad_width=1, mode="edge")
    mean = (
        padded[:-2, :-2]
        + padded[:-2, 1:-1]
        + padded[:-2, 2:]
        + padded[1:-1, :-2]
        + padded[1:-1, 1:-1]
        + padded[1:-1, 2:]
        + padded[2:, :-2]
        + padded[2:, 1:-1]
        + padded[2:, 2:]
    ) / 9.0
    sq_mean = (
        padded[:-2, :-2] ** 2
        + padded[:-2, 1:-1] ** 2
        + padded[:-2, 2:] ** 2
        + padded[1:-1, :-2] ** 2
        + padded[1:-1, 1:-1] ** 2
        + padded[1:-1, 2:] ** 2
        + padded[2:, :-2] ** 2
        + padded[2:, 1:-1] ** 2
        + padded[2:, 2:] ** 2
    ) / 9.0
    variance = np.maximum(sq_mean - mean**2, 0.0)
    return np.sqrt(variance)


def _luminance_entropy(luminance: np.ndarray) -> float:
    """Compute normalized 8-bit Shannon entropy in [0.0, 1.0]."""
    quantized = np.clip(np.rint(luminance), 0, 255).astype(np.uint8)
    counts = np.bincount(quantized.ravel(), minlength=256)
    total = int(quantized.size)
    if total == 0:
        return 0.0
    nonzero = counts[counts > 0].astype(np.float64)
    probs = nonzero / float(total)
    entropy_bits = float(-np.sum(probs * np.log2(probs)))
    return float(np.clip(entropy_bits / 8.0, 0.0, 1.0))


def compute_region_metrics(region_pixels: np.ndarray) -> RegionMetrics:
    """Compute deterministic spatial texture, entropy, and clipping metrics for a region.

    Args:
        region_pixels: Array of shape ``(H, W, C)`` with ``C >= 3`` and ``uint8`` values.
    """
    if region_pixels.ndim != 3 or region_pixels.shape[2] < 3:
        raise ValueError("region_pixels must have shape (H, W, C) with C >= 3.")
    if region_pixels.shape[0] == 0 or region_pixels.shape[1] == 0:
        raise ValueError("region_pixels must be non-empty.")

    rgb = region_pixels[:, :, :3]
    luminance = _compute_luminance(rgb)
    grad_mag = _sobel_gradient_magnitude(luminance)
    local_std = _local_patch_std(luminance)

    gradient_energy = float(np.clip(np.mean(grad_mag) / _GRADIENT_NORM, 0.0, 1.0))
    edge_density = float(np.mean(grad_mag >= _EDGE_THRESHOLD))
    flat_ratio = float(np.mean(grad_mag < _FLAT_GRADIENT_THRESHOLD))
    local_variance = float(np.clip(np.mean(local_std) / _LOCAL_STD_NORM, 0.0, 1.0))
    entropy = _luminance_entropy(luminance)
    clipped_ratio = float(np.mean((rgb <= _LOW_CLIP_BOUND) | (rgb >= _HIGH_CLIP_BOUND)))
    mean_luminance = float(np.mean(luminance))

    return RegionMetrics(
        edge_density=round(edge_density, 4),
        gradient_energy=round(gradient_energy, 4),
        local_variance=round(local_variance, 4),
        entropy=round(entropy, 4),
        clipped_ratio=round(clipped_ratio, 4),
        flat_ratio=round(flat_ratio, 4),
        mean_luminance=round(mean_luminance, 2),
    )


def classify_suitability_tier(score: float) -> SuitabilityTier:
    """Map a deterministic 0-100 score to a suitability tier."""
    if score >= 65.0:
        return "high"
    if score >= 40.0:
        return "medium"
    if score >= 25.0:
        return "low"
    return "unsuitable"


def score_region_metrics(metrics: RegionMetrics) -> tuple[float, SuitabilityTier, tuple[str, ...]]:
    """Compute a deterministic 0-100 region suitability score, tier, and reason tags."""
    positive_signal = (
        _WEIGHT_GRADIENT * metrics.gradient_energy
        + _WEIGHT_VARIANCE * metrics.local_variance
        + _WEIGHT_ENTROPY * metrics.entropy
        + _WEIGHT_EDGE * metrics.edge_density
    )
    penalty = _PENALTY_FLAT * metrics.flat_ratio + _PENALTY_CLIPPED * metrics.clipped_ratio
    raw_score = (positive_signal - penalty) * 100.0
    score = round(float(np.clip(raw_score, 0.0, 100.0)), 2)
    tier = classify_suitability_tier(score)

    reasons: list[str] = []
    if metrics.gradient_energy >= 0.50:
        reasons.append("high_gradient_texture")
    elif metrics.gradient_energy >= 0.25:
        reasons.append("moderate_gradient_texture")

    if metrics.edge_density >= 0.40:
        reasons.append("strong_edge_density")

    if metrics.entropy >= 0.70:
        reasons.append("high_local_entropy")
    elif metrics.entropy < 0.30:
        reasons.append("low_entropy_uniform_tones")

    if metrics.flat_ratio >= 0.60:
        reasons.append("low_texture_flat_region")

    if metrics.clipped_ratio >= 0.20:
        reasons.append("high_saturation_clipping")

    if not reasons:
        reasons.append("balanced_signal_profile")

    return score, tier, tuple(reasons)
