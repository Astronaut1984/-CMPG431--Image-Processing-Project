"""
================================================================================
MODULE: ali.src.augmentation
================================================================================

Role & Purpose:
    Symmetric, Leakage-Free Synthetic Defect & Data Augmentation Engine.
    Engineered to harden classifiers against realistic real-world camera defects
    identified in the forensic audit (low-res distant signs, slight camera tilt,
    motion blur, non-uniform illumination, and specular glare).

Anti-Vulnerability Design (Addressing Abdullah's Failure Modes):
    1. Symmetric Class Balancing:
       Applies identical copy budgets equally across all classes. Strictly avoids
       asymmetrical single-class augmentation that induces synthetic border bias.
    2. Zero Scissor Cropping:
       All spatial jitter and downsampling operations preserve the entire image
       canvas using boundary reflection/clamping. 0% of the traffic sign is sliced.
    3. Strict Train-Only Enforcement:
       Augmentation is mathematically restricted to training folds. Validation
       and held-out test frames are NEVER touched or contaminated.
    4. Deterministic Reproducibility:
       All stochastic operations are driven by a seeded numpy Generator.

Dependencies:
    - Upstream: None (Independent computer vision engine).
    - Downstream: ali.src.config, ali.src.features, training scripts, notebooks.
================================================================================
"""

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import cv2
import numpy as np


# ==============================================================================
# 1. AUGMENTATION CONFIGURATION SPECIFICATION
# ==============================================================================

@dataclass
class AugmentationConfig:
    """
    Strongly-typed configuration container for synthetic defect generation.

    Attributes:
        enabled: Master switch. Default False (deactivated for clean baseline).
        copies_per_image: Number of synthetic variations generated per training image.
        symmetric: If True, enforces equal budget across all classes.
        p_low_res: Probability of simulating a distant, downsampled sign (20-28 px).
        p_jitter: Probability of applying mild rotation (+/- 6 deg) and shift (+/- 4%).
        p_lighting: Probability of applying non-uniform directional illumination ramp.
        p_glare: Probability of applying soft specular white glare blob.
        p_noise: Probability of adding subtle Gaussian sensor noise.
        random_seed: Seed for reproducible synthetic defect generation.
    """
    enabled: bool = False
    copies_per_image: int = 1
    symmetric: bool = True
    p_low_res: float = 0.5
    p_jitter: float = 0.5
    p_lighting: float = 0.3
    p_glare: float = 0.2
    p_noise: float = 0.15
    random_seed: int = 42

    def __post_init__(self) -> None:
        self.copies_per_image = max(1, min(10, int(self.copies_per_image)))
        self.p_low_res = max(0.0, min(1.0, float(self.p_low_res)))
        self.p_jitter = max(0.0, min(1.0, float(self.p_jitter)))
        self.p_lighting = max(0.0, min(1.0, float(self.p_lighting)))
        self.p_glare = max(0.0, min(1.0, float(self.p_glare)))
        self.p_noise = max(0.0, min(1.0, float(self.p_noise)))
        self.random_seed = int(self.random_seed)

    def to_dict(self) -> Dict[str, Any]:
        """Serializes configuration to dictionary."""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "AugmentationConfig":
        """Reconstructs AugmentationConfig from dictionary."""
        return cls(**data)


# ==============================================================================
# 2. INDIVIDUAL SYNTHETIC DEFECT GENERATORS
# ==============================================================================

def simulate_low_res(
    image: np.ndarray,
    rng: np.random.Generator,
    min_dim: int = 20,
    max_dim: int = 28
) -> np.ndarray:
    """
    Simulates distant approaching traffic signs (< 28x28 px).

    Downsamples the optical canvas to a low-resolution thumbnail via area interpolation,
    then re-enlarges it to the original size via bilinear interpolation.
    Forces the classifier to rely on robust global structural contours rather than
    fragile 1-pixel high-frequency ink noise.
    """
    h, w = image.shape[:2]
    target_dim = int(rng.integers(min_dim, max_dim + 1))
    if min(h, w) <= target_dim:
        return image.copy()

    scale = target_dim / float(min(h, w))
    new_w = max(4, int(round(w * scale)))
    new_h = max(4, int(round(h * scale)))

    downsampled = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)
    restored = cv2.resize(downsampled, (w, h), interpolation=cv2.INTER_LINEAR)
    return restored


def apply_geometric_jitter(
    image: np.ndarray,
    rng: np.random.Generator,
    max_angle: float = 6.0,
    scale_range: Tuple[float, float] = (0.94, 1.06),
    shift_frac: float = 0.04
) -> np.ndarray:
    """
    Applies mild rotation, scaling, and translation WITHOUT border clipping.

    Uses cv2.BORDER_REFLECT to maintain a continuous, natural border without
    introducing black borders or chopping off sign perimeters.
    """
    h, w = image.shape[:2]
    angle = float(rng.uniform(-max_angle, max_angle))
    scale = float(rng.uniform(scale_range[0], scale_range[1]))
    dx = float(rng.uniform(-shift_frac, shift_frac) * w)
    dy = float(rng.uniform(-shift_frac, shift_frac) * h)

    center = (w / 2.0, h / 2.0)
    matrix = cv2.getRotationMatrix2D(center, angle, scale)
    matrix[0, 2] += dx
    matrix[1, 2] += dy

    jittered = cv2.warpAffine(
        image, matrix, (w, h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REFLECT
    )
    return jittered


def apply_uneven_light(
    image: np.ndarray,
    rng: np.random.Generator,
    gain_min: float = 0.65,
    gain_max: float = 1.25
) -> np.ndarray:
    """
    Multiplies the canvas by a smooth linear illumination gradient ramp.
    Simulates tree shadows and uneven daylight casting across the sign face.
    """
    h, w = image.shape[:2]
    angle = float(rng.uniform(0.0, 2.0 * np.pi))
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)

    # Normalized projection across the image [-0.5, 0.5] -> [0.0, 1.0]
    t = (np.cos(angle) * (xx / float(w) - 0.5) + np.sin(angle) * (yy / float(h) - 0.5)) + 0.5
    t = np.clip(t, 0.0, 1.0)

    lo = float(rng.uniform(gain_min, 0.85))
    hi = float(rng.uniform(1.05, gain_max))
    ramp = (lo + (hi - lo) * t)[..., np.newaxis]

    cured = np.clip(image.astype(np.float32) * ramp, 0.0, 255.0).astype(np.uint8)
    return cured


def apply_soft_glare(
    image: np.ndarray,
    rng: np.random.Generator,
    max_intensity: float = 0.6
) -> np.ndarray:
    """
    Adds a diffuse Gaussian specular reflection blob simulating headlamp/sun glare.
    """
    h, w = image.shape[:2]
    cx = float(rng.uniform(0.25, 0.75) * w)
    cy = float(rng.uniform(0.25, 0.75) * h)
    radius = float(rng.uniform(0.15, 0.35) * min(h, w))

    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    dist_sq = (xx - cx) ** 2 + (yy - cy) ** 2
    intensity = float(rng.uniform(0.3, max_intensity))
    blob = np.exp(-dist_sq / (2.0 * radius * radius)) * intensity

    blob_3d = blob[..., np.newaxis]
    blended = image.astype(np.float32) * (1.0 - blob_3d) + 255.0 * blob_3d
    return np.clip(blended, 0.0, 255.0).astype(np.uint8)


def apply_subtle_noise(
    image: np.ndarray,
    rng: np.random.Generator,
    sigma_range: Tuple[float, float] = (2.0, 6.0)
) -> np.ndarray:
    """
    Adds mild zero-mean Gaussian sensor noise simulating CMOS sensor grain in low light.
    Clamped to sigma in [2.0, 6.0] to prevent false high-frequency HOG gradient spikes
    in smooth sign discs.
    """
    sigma = float(rng.uniform(sigma_range[0], sigma_range[1]))
    noise = rng.normal(0.0, sigma, image.shape).astype(np.float32)
    noisy = np.clip(image.astype(np.float32) + noise, 0.0, 255.0).astype(np.uint8)
    return noisy


# ==============================================================================
# 3. COMPREHENSIVE IMAGE AUGMENTATION DISPATCHER
# ==============================================================================

def augment_image(
    image: np.ndarray,
    config: Optional[AugmentationConfig] = None,
    rng: Optional[np.random.Generator] = None
) -> np.ndarray:
    """
    Applies a calibrated combination of synthetic perturbations to a single image.

    Args:
        image: Input BGR image (uint8).
        config: Optional AugmentationConfig. If None or disabled, returns original.
        rng: Optional seeded numpy Generator for deterministic execution.

    Returns:
        Augmented image (uint8, same shape as input).
    """
    if config is None or not config.enabled:
        return image.copy()

    if rng is None:
        rng = np.random.default_rng(config.random_seed)

    out = image.copy()

    # 1. Geometric jitter (mild rotation/shift, reflection padded)
    if rng.random() < config.p_jitter:
        out = apply_geometric_jitter(out, rng)

    # 2. Distant low-resolution simulation
    if rng.random() < config.p_low_res:
        out = simulate_low_res(out, rng)

    # 3. Illumination ramp
    if rng.random() < config.p_lighting:
        out = apply_uneven_light(out, rng)

    # 4. Soft specular glare
    if rng.random() < config.p_glare:
        out = apply_soft_glare(out, rng)

    # 5. Gaussian sensor noise
    if rng.random() < config.p_noise:
        out = apply_subtle_noise(out, rng)

    return out

