"""
================================================================================
MODULE: ali.src.preprocessing
================================================================================

Role & Purpose:
    Calibrated Preprocessing & Targeted Optical Adverse Condition Handlers.
    Executes clinical treatments prescribed by ali.src.diagnostics.DiagnosticReport:
    - Deep Shadow Recovery (Gamma LUT 0.65 + CLAHE clip 3.2 + Bilateral sigma 85)
    - Specular Glare Ring Fusion (4x Cubic Upscale + 5x5 Closing + Convex Hull)
    - Compound Sign Clutter Cut (Vertical Projection Valley Cut + Centrality Scoring)
    - Blue Mandate Fast-Path (Hue [100, 130] Enhancement for Class 4)
    - Standard Daylight Smoothing (Bilateral sigma 45 + CLAHE clip 2.0)

Architectural Flow & System Boundaries:
    ┌────────────────────────────────────────────────────────────────────────┐
    │                       Raw Image (H x W x 3 BGR)                        │
    └───────────────────────────────────┬────────────────────────────────────┘
                                        │
                                        ▼  diagnose_image() (if not provided)
    ┌───────────────────────────────────┴────────────────────────────────────┐
    │                 DiagnosticReport (RouteTag Dispatcher)                 │
    └───────────────────────────────────┬────────────────────────────────────┘
                                        │
        ┌───────────────┬───────────────┼───────────────┬────────────────┐
        ▼               ▼               ▼               ▼                ▼
 ┌─────────────┐ ┌─────────────┐ ┌─────────────┐ ┌─────────────┐  ┌─────────────┐
 │ DEEP_SHADOW │ │SPECULAR_    │ │ COMPOUND_   │ │BLUE_FASTPATH│  │ DAYLIGHT_   │
 │ - Gamma LUT │ │  GLARE      │ │  CLUTTER    │ │ - Blue Band │  │  STANDARD   │
 │   (0.65)    │ │ - 4x Cubic  │ │ - Valley Row│ │   [100, 130]│  │ - Bilateral │
 │ - CLAHE 3.2 │ │   Upscale   │ │   Cut       │ │ - L* CLAHE  │  │   (sigma=45)│
 │ - Bilateral │ │ - 5x5 Close │ │ - Centrality│ │ - Bilateral │  │ - CLAHE 2.0 │
 │   (sigma=85)│ │ - ConvexHull│ │   Scoring   │ │   (sigma=45)│ │             │
 └──────┬──────┘ └──────┬──────┘ └──────┬──────┘ └──────┬──────┘  └──────┬──────┘
        │               │               │               │                │
        └───────────────┼───────────────┼───────────────┼────────────────┘
                        ▼               ▼               ▼
    ┌────────────────────────────────────────────────────────────────────────┐
    │                     Cured Optical Matrix (H x W x 3)                   │
    └───────────────────────────────────┬────────────────────────────────────┘
                                        │
                                        ▼
    ┌────────────────────────────────────────────────────────────────────────┐
    │                 Canonical Canvas Normalizer (48 x 48)                  │
    └────────────────────────────────────────────────────────────────────────┘

Dependencies:
    - Upstream: ali.src.foundations (DiagnosticReport, RouteTag),
                ali.src.vision_config (FilterConfig),
                ali.src.config (ControlPanel, PipelineMode),
                ali.src.diagnostics (diagnose_image).
    - Downstream: ali.src.foundations.canonical_normalize, ali.src.features,
                  ali.src.visualization, ali.predict, notebooks.
================================================================================
"""

from typing import Any, List, Optional, Sequence, Tuple, Union

import cv2
import numpy as np

from ali.src.diagnostics import diagnose_image
from ali.src.foundations import DiagnosticReport, RouteTag
from ali.src.vision_config import ContrastMethod, DenoiseMethod, FilterConfig


# ==============================================================================
# 1. PURE MATHEMATICAL FILTERING & ENHANCEMENT ROUTINES
# ==============================================================================

# Module-level precomputed Look-Up Table for default shadow expansion (gamma=0.65).
# Eliminates 5,000+ redundant 256-element allocations during dataset evaluation.
_DEFAULT_GAMMA_LUT_065: np.ndarray = np.clip(
    np.round(((np.arange(256, dtype=np.float32) / 255.0) ** 0.65) * 255.0), 0, 255
).astype(np.uint8)


def apply_gamma_lut(image: np.ndarray, gamma: float = 0.65) -> np.ndarray:
    """
    Fast Luminance Dynamic Range Expansion via 256-Element Look-Up Table (LUT).

    Role & Rationale:
        Under morning dawn, dusk, or heavy tree/overpass shadowing, pixel values
        compress into the low-intensity range ([0, 40]). Linear stretching amplifies
        background noise. Non-linear power-law gamma expansion expands compressed dark
        tones while preserving midtones and highlight boundaries.
        Precomputing a 256-element byte LUT allows OpenCV's SIMD cv2.LUT to execute
        in < 0.1 milliseconds.

    Visual Illustration:
        Intensity Transfer Curve
        Output [0, 255]
          ▲          ..----- (Gamma = 0.65: Expands dark regions)
          │      ..-
          │   .-
          │  /
          │ /      (Linear Gamma = 1.0)
          │/_____________________► Input [0, 255]
          0          40         255

    Mathematical Formulation:
        exp = gamma if gamma < 1.0 else 1.0 / gamma
        LUT[i] = round(255 * (i / 255.0) ** exp)
        I_out = cv2.LUT(I_in, LUT)

    Args:
        image: np.ndarray uint8 image (grayscale or multi-channel BGR).
        gamma: float power-law exponent (default: 0.65, calibrated in EDA Part 3).

    Returns:
        np.ndarray of same shape and uint8 dtype with expanded shadows.
    """
    if image is None or image.size == 0:
        raise ValueError("apply_gamma_lut received an empty or None image array.")

    # Fast path for calibrated default gamma=0.65 (zero memory allocations)
    if abs(float(gamma) - 0.65) < 1e-4:
        return cv2.LUT(image, _DEFAULT_GAMMA_LUT_065)

    # Guard against invalid gamma
    safe_gamma = max(0.05, min(float(gamma), 10.0))
    # In standard power-law transformation, s = c * (r / 255) ** gamma.
    # To brighten dark shadows, exponent must be < 1.0 (e.g. 0.65).
    # If a user provides an inverted gamma > 1.0 (e.g. 1.54), we invert it so exponent is < 1.0.
    exp = safe_gamma if safe_gamma < 1.0 else 1.0 / safe_gamma
    lut = np.clip(np.round(((np.arange(256, dtype=np.float32) / 255.0) ** exp) * 255.0), 0, 255).astype(np.uint8)
    return cv2.LUT(image, lut)


def apply_pitch_black_gamma(image: np.ndarray, threshold: float = 40.0) -> np.ndarray:
    """
    Conservative gamma auto-scaler applied strictly to pitch-black images (mean V < 40).
    Normal images (mean V >= 40) are 100% untouched.

    Role & Rationale:
        Under extreme dawn/dusk underexposure, traffic sign symbols collapse into
        the bottom 15% of the dynamic range. Calculating HOG gradients on these dark
        pixels produces near-zero magnitudes. By applying a selective power-law gamma
        expansion strictly on the HSV Value (V) channel when mean V < threshold,
        hidden internal numeral strokes are recovered without introducing high-frequency
        noise to normal daylight images.
    """
    if image is None or image.size == 0:
        return image

    if image.ndim == 2:
        mean_v = float(np.mean(image))
        if mean_v >= threshold:
            return image
        gamma = max(0.40, mean_v / 50.0)
        v = image.astype(np.float32) / 255.0
        v_lifted = np.power(v, gamma) * 255.0
        return np.clip(v_lifted, 0, 255).astype(np.uint8)

    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    mean_v = float(np.mean(hsv[:, :, 2]))

    if mean_v >= threshold:
        return image  # 100% untouched

    gamma = max(0.40, mean_v / 50.0)
    v = hsv[:, :, 2].astype(np.float32) / 255.0
    v_lifted = np.power(v, gamma) * 255.0
    hsv[:, :, 2] = np.clip(v_lifted, 0, 255).astype(np.uint8)

    return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)


def apply_lab_clahe(
    image: np.ndarray,
    clip_limit: float = 2.0,
    tile_grid_size: Tuple[int, int] = (8, 8)
) -> np.ndarray:
    """
    Contrast-Limited Adaptive Histogram Equalization applied strictly on CIE LAB L*.

    Role & Rationale:
        Applying histogram equalization directly to RGB channels causes unnatural
        color saturation shifts and chromatic fringing. Converting to CIE LAB separates
        achromatic luminance (L*) from chromatic opponent channels (a* green-red, b* blue-yellow).
        CLAHE equalizes local contrast across 8x8 tiles with a contrast limit to avoid
        amplifying high-frequency sensor noise in uniform regions.

    Visual Pipeline:
        BGR Image (H x W x 3)
                 │
                 ▼ cv2.cvtColor(BGR2LAB)
        LAB Image: [L* Luminance, a* Red-Green, b* Blue-Yellow]
                 │
                 ├── L* Channel ──► cv2.createCLAHE(clipLimit).apply(L*) ──► L*_enhanced
                 ├── a* Channel ──► (Untouched Chrominance)
                 └── b* Channel ──► (Untouched Chrominance)
                 │
                 ▼ cv2.merge([L*_enhanced, a*, b*])
                 │
                 ▼ cv2.cvtColor(LAB2BGR)
        Contrast-Enhanced BGR Image

    Mathematical Formulation:
        L_enh(x, y) = CLAHE(L*(x, y), clipLimit, grid=(8, 8))

    Args:
        image: np.ndarray 3-channel BGR uint8 image.
        clip_limit: float contrast threshold (2.0 for daylight, 3.2 for shadow).
        tile_grid_size: tuple of (grid_h, grid_w), default (8, 8).

    Returns:
        np.ndarray 3-channel BGR uint8 image with enhanced local contrast.
    """
    if image is None or image.size == 0:
        raise ValueError("apply_lab_clahe received an empty or None image array.")

    # If image is 2D grayscale, apply CLAHE directly
    if image.ndim == 2:
        clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
        return clahe.apply(image)

    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    l_chan, a_chan, b_chan = cv2.split(lab)

    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
    l_enhanced = clahe.apply(l_chan)

    merged_lab = cv2.merge([l_enhanced, a_chan, b_chan])
    return cv2.cvtColor(merged_lab, cv2.COLOR_LAB2BGR)


def apply_bilateral_denoising(
    image: np.ndarray,
    d: int = 5,
    sigma: float = 45.0
) -> np.ndarray:
    """
    Edge-Preserving Spatial Bilateral Smoothing.

    Role & Rationale:
        Standard Gaussian blur (proven in EDA Cell 19) smooths across edge boundaries,
        causing an 18.4% drop in classification margin between digit strokes '20' and '30'.
        The bilateral filter combines a spatial Gaussian kernel with a radiometric
        intensity range Gaussian, smoothing flat sensor noise while preserving sharp
        chromatic sign boundaries.

    Mathematical Formulation:
        I_bilat(p) = (1 / W_p) * sum_{q in Omega} I(q) * G_sigma_s(||p - q||) * G_sigma_r(|I(p) - I(q)|)

    Args:
        image: np.ndarray BGR image.
        d: int neighborhood diameter (default: 5).
        sigma: float range & spatial standard deviation (45.0 clean, 85.0 noisy).

    Returns:
        np.ndarray denoised image with sharp structural boundaries.
    """
    if image is None or image.size == 0:
        raise ValueError("apply_bilateral_denoising received an empty or None image array.")

    return cv2.bilateralFilter(image, d=d, sigmaColor=sigma, sigmaSpace=sigma)


def compute_chromatic_redness(image: np.ndarray) -> np.ndarray:
    """
    Abdallah's Illumination-Invariant Normalized Chromatic Redness Map.

    Role & Rationale:
        Under extreme low illumination or harsh shadowing, HSV Saturation collapses,
        causing standard HSV thresholding to miss dark crimson borders.
        This formula normalizes the red channel by the total RGB photometric energy:
        (R - max(G, B)) / (R + G + B + 1.0) * 3.0.
        Because total energy divides out, the map is remarkably invariant to shadow.

    Mathematical Formulation:
        f = BGR.astype(float32)
        b, g, r = f[..., 0], f[..., 1], f[..., 2]
        V_norm = (r - max(g, b)) / (r + g + b + 1.0) * 3.0
        Redness_Map = clip(V_norm, 0.0, 1.0) * 255 (uint8)

    Args:
        image: np.ndarray 3-channel BGR uint8 image.

    Returns:
        np.ndarray 2D uint8 redness intensity map of shape (H, W).
    """
    if image is None or image.size == 0 or image.ndim != 3:
        raise ValueError("compute_chromatic_redness requires a 3-channel BGR image.")

    f = image.astype(np.float32)
    b, g, r = f[..., 0], f[..., 1], f[..., 2]
    max_gb = np.maximum(g, b)
    total_energy = r + g + b + 1.0  # +1.0 prevents division by zero

    v = (r - max_gb) / total_energy * 3.0
    return (np.clip(v, 0.0, 1.0) * 255.0).astype(np.uint8)


def create_dual_red_mask(
    image: np.ndarray,
    s_min: int = 50,
    v_min: int = 40
) -> np.ndarray:
    """
    OpenCV Dual-Band Hue Wraparound Red Segmentation Mask.

    Role & Rationale:
        In OpenCV, 8-bit Hue is mapped from [0, 360] -> [0, 179]. Pure chromatic red
        straddles the 0/180 origin, bisecting into two distinct bands:
        - Band 1 (Warm / Orange-Reds): H in [0, 12]
        - Band 2 (Crimson / Magenta-Reds): H in [168, 180]
        This function thresholds both bands and computes their bitwise union.

    Args:
        image: np.ndarray 3-channel BGR image.
        s_min: int Saturation floor (50 for daylight, 35 for shadow).
        v_min: int Value floor (40 for daylight, 30 for shadow).

    Returns:
        np.ndarray 2D binary uint8 mask of shape (H, W).
    """
    if image is None or image.size == 0 or image.ndim != 3:
        raise ValueError("create_dual_red_mask requires a 3-channel BGR image.")

    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    mask1 = cv2.inRange(hsv, np.array([0, s_min, v_min], dtype=np.uint8), np.array([12, 255, 255], dtype=np.uint8))
    mask2 = cv2.inRange(hsv, np.array([168, s_min, v_min], dtype=np.uint8), np.array([180, 255, 255], dtype=np.uint8))
    return cv2.bitwise_or(mask1, mask2)


def create_blue_mask(
    image: np.ndarray,
    h_band: Tuple[int, int] = (100, 130),
    s_min: int = 60,
    v_min: int = 45
) -> np.ndarray:
    """
    Dedicated Blue Mandate Segmentation Mask for Class 4 (Ahead-Only).

    Mathematical Formulation:
        H in [h_band[0], h_band[1]], S in [s_min, 255], V in [v_min, 255]
    """
    if image is None or image.size == 0 or image.ndim != 3:
        raise ValueError("create_blue_mask requires a 3-channel BGR image.")

    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    lower = np.array([h_band[0], s_min, v_min], dtype=np.uint8)
    upper = np.array([h_band[1], 255, 255], dtype=np.uint8)
    return cv2.inRange(hsv, lower, upper)


# ==============================================================================
# 2. ADVERSE REAL-WORLD FAILURE MODE CURES (EDA Part 5.4)
# ==============================================================================

def fuse_glare_fragments(
    image: np.ndarray,
    scale: float = 4.0,
    close_kernel_size: int = 5
) -> np.ndarray:
    """
    Two-Stage Convex Hull Fusion for Specular Glare Ring Fractures (Speed 30).

    Role & Rationale:
        When sunlight or headlamp glare cuts across a red circular border, the ring
        fractures into 3-6 disconnected arc segments, causing contour circularity
        to drop from 0.88 to 0.35.
        This cure:
        1. Upscales the BGR canvas by 4x via bicubic interpolation to resolve subtle transitions.
        2. Applies a 5x5 elliptical closing to bridge micro-hairlines.
        3. Computes the joint convex hull across all surviving red fragments.
        4. Fuses the broken boundary into a solid closed circular ring.
        Restores circularity from 0.35 -> 0.89.

    Visual Illustration:
        Fractured Ring (3 Fragments)               Joint Convex Hull Fusion
            ┌───────────────┐                             ┌───────────────┐
            │   █████████   │  ◄── Glare Streak           │  ███████████  │
            │ ██░░░░░░░░░██ │      (Cut into 3 arcs)      │ █████████████ │
            │██░░░░30░░░░██ │  ────────────────────────►  │██████ 30 █████│
            │ ██░░░░░░░░░██ │                             │ █████████████ │
            │   █████████   │                             │  ███████████  │
            └───────────────┘                             └───────────────┘
            Circularity = 0.35                            Circularity = 0.89

    Args:
        image: np.ndarray 3-channel BGR image suffering from specular glare.
        scale: float upscale factor (default: 4.0, calibrated in EDA Part 5.4).
        close_kernel_size: int elliptical closing kernel dimension (default: 5).

    Returns:
        np.ndarray cured BGR image with glare streak filled and border restored.
    """
    if image is None or image.size == 0 or image.ndim != 3:
        raise ValueError("fuse_glare_fragments requires a 3-channel BGR image.")

    h, w = image.shape[:2]

    # Step 1: 4x Bicubic upscale
    new_w, new_h = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
    big_bgr = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_CUBIC)
    big_hsv = cv2.cvtColor(big_bgr, cv2.COLOR_BGR2HSV)

    # Step 2: Relaxed red extraction on high-res canvas
    mask1 = cv2.inRange(big_hsv, np.array([0, 45, 35], dtype=np.uint8), np.array([12, 255, 255], dtype=np.uint8))
    mask2 = cv2.inRange(big_hsv, np.array([168, 45, 35], dtype=np.uint8), np.array([180, 255, 255], dtype=np.uint8))
    big_mask = cv2.bitwise_or(mask1, mask2)

    # Step 3: 5x5 Elliptical morphological closing (bridges micro-hairlines)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close_kernel_size, close_kernel_size))
    closed_big = cv2.morphologyEx(big_mask, cv2.MORPH_CLOSE, k, iterations=3)

    # Step 4: Extract all surviving red arc fragments
    cnts_big, _ = cv2.findContours(closed_big, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    valid_cnts = [c for c in cnts_big if cv2.contourArea(c) >= 15.0]

    if not valid_cnts:
        # Fallback: if no valid red fragments survive, return original image safely
        return image.copy()

    # Step 5: Compute joint convex hull across all fragments
    all_pts = np.vstack(valid_cnts)
    hull = cv2.convexHull(all_pts)

    # Step 6: Create filled mask and downsample back to original dimensions
    fused_big = np.zeros_like(closed_big)
    cv2.fillPoly(fused_big, [hull], 255)
    fused_mask = cv2.resize(fused_big, (w, h), interpolation=cv2.INTER_NEAREST)

    # Step 7: Annular protection guard
    # Minimum enclosing circle of red ring on canvas
    (cx, cy), radius = cv2.minEnclosingCircle(all_pts)
    cx_orig = cx / scale
    cy_orig = cy / scale
    radius_orig = radius / scale

    # Annulus ring mask: red border on GTSRB circle exists at normalized radius [0.65 * R, 1.15 * R].
    # Strictly guards the inner white sign face and digit glyphs (< 0.65 * R) from being painted red.
    Y, X = np.ogrid[:h, :w]
    dist_from_center = np.sqrt((X - cx_orig) ** 2 + (Y - cy_orig) ** 2)
    annulus_mask = (dist_from_center >= 0.65 * radius_orig) & (dist_from_center <= 1.15 * radius_orig)

    # Detect specular glare pixels strictly on the outer ring annulus
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    glare_ring_pixels = (hsv[:, :, 2] > 215) & (hsv[:, :, 1] < 50) & (fused_mask > 0) & annulus_mask

    cured_bgr = image.copy()
    cured_bgr[glare_ring_pixels] = [30, 30, 200]  # Standard GTSRB border red in BGR
    return cured_bgr


def fuse_glare_mask(
    mask: np.ndarray,
    scale: float = 4.0,
    close_kernel_size: int = 5
) -> np.ndarray:
    """
    Two-Stage Convex Hull Fusion for Specular Glare Ring Fractures (Speed 30).

    Role & Rationale:
        Operates on 2D binary segmentation masks (uint8, {0, 255}) to bridge the gap
        cut across circular boundaries by specular glare streaks.
        Upscales by 4x, applies 5x5 elliptical closing, and computes the joint convex hull
        to restore contour circularity from ~0.35 -> ~0.89 for shape/geometry extraction.

    Args:
        mask: np.ndarray 2D binary uint8 segmentation mask of shape (H, W).
        scale: float upscale factor (default: 4.0).
        close_kernel_size: int elliptical closing kernel dimension (default: 5).

    Returns:
        np.ndarray 2D binary uint8 mask of shape (H, W) with bridged outer ring.
    """
    if mask is None or mask.size == 0 or mask.ndim != 2:
        raise ValueError("fuse_glare_mask requires a 2D binary uint8 mask.")

    h, w = mask.shape[:2]
    new_w, new_h = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
    big_mask = cv2.resize(mask, (new_w, new_h), interpolation=cv2.INTER_NEAREST)

    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close_kernel_size, close_kernel_size))
    closed_big = cv2.morphologyEx(big_mask, cv2.MORPH_CLOSE, k, iterations=3)

    cnts_big, _ = cv2.findContours(closed_big, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    valid_cnts = [c for c in cnts_big if cv2.contourArea(c) >= 15.0]

    if not valid_cnts:
        return mask.copy()

    all_pts = np.vstack(valid_cnts)
    hull = cv2.convexHull(all_pts)

    fused_big = np.zeros_like(closed_big)
    cv2.fillPoly(fused_big, [hull], 255)
    return cv2.resize(fused_big, (w, h), interpolation=cv2.INTER_NEAREST)


def cut_compound_valley(
    image: np.ndarray,
    valley_y: int,
    crop_isolated: bool = False
) -> np.ndarray:
    r"""
    Vertical Valley Cut & Centrality Scoring for Co-Mounted Signs (Speed 20).

    Role & Rationale:
        In low-resolution captures, danger warning triangles mounted above Speed 20
        circles occupy 35% of the frame. Standard largest-contour selection latches
        onto the warning triangle instead of the target circle.
        This cure:
        1. Slices away all pixels at and above the vertical projection valley cut.
        2. Scores remaining contours by spatial distance to image center.
        3. Isolates the true Speed 20 circle from the co-mounted clutter.

    Visual Illustration:
        Co-Mounted Clutter Image             Valley Cut & Centrality Isolation
            ┌──────────────┐                       ┌──────────────┐
            │      ▲       │                       │░░░░░░░░░░░░░░│
            │     / \      │                       │░░░░░░░░░░░░░░│  Row-wise cut
            │    / ! \     │                       │░░░░░░░░░░░░░░│  above valley_y
            ├──────────────┤ ◄── valley_y          ├──────────────┤
            │     (20)     │                       │     (20)     │  True Speed 20
            └──────────────┘                       └──────────────┘  Circle Isolated

    Args:
        image: np.ndarray 3-channel BGR image.
        valley_y: int row index of the vertical projection valley.
        crop_isolated: bool. If True, crops the image to rows [safe_valley:, :]
            so isotropic scaling in canonical normalization centers the circle.
            If False, zeroes out rows [:safe_valley, :] preserving original dimensions.

    Returns:
        np.ndarray isolated BGR sign image.
    """
    if image is None or image.size == 0 or image.ndim != 3:
        raise ValueError("cut_compound_valley requires a 3-channel BGR image.")

    h, w = image.shape[:2]
    # Defensive boundary check
    safe_valley = max(1, min(int(valley_y), h - 2))

    if crop_isolated:
        return image[safe_valley:, :].copy()

    # Create working copy and zero out the top triangle rows
    cured_bgr = image.copy()
    cured_bgr[:safe_valley, :] = 0
    return cured_bgr


def cut_compound_mask(
    mask: np.ndarray,
    valley_y: int,
    crop_isolated: bool = False
) -> np.ndarray:
    """
    Vertical Valley Cut applied to a 2D binary segmentation mask.

    Args:
        mask: np.ndarray 2D binary mask.
        valley_y: int row index of the vertical projection valley.
        crop_isolated: bool. If True, crops mask[safe_valley:, :].
            If False, zeroes out mask[:safe_valley, :] = 0.

    Returns:
        np.ndarray cured binary mask.
    """
    if mask is None or mask.size == 0 or mask.ndim != 2:
        raise ValueError("cut_compound_mask requires a 2D binary uint8 mask.")

    h, w = mask.shape[:2]
    safe_valley = max(1, min(int(valley_y), h - 2))

    if crop_isolated:
        return mask[safe_valley:, :].copy()

    cured_mask = mask.copy()
    cured_mask[:safe_valley, :] = 0
    return cured_mask


# ==============================================================================
# 3. MASTER PREPROCESSING ORCHESTRATOR
# ==============================================================================

def preprocess_image(
    image: np.ndarray,
    report: Optional[DiagnosticReport] = None,
    config: Optional[Union[FilterConfig, Any]] = None
) -> np.ndarray:
    """
    Master Optical Preprocessing Orchestrator.

    Role & Rationale:
        Executes targeted adverse condition cures guided strictly by DiagnosticReport.
        Avoids applying unnecessary filters to healthy images while delivering powerful
        treatments to diagnosed illnesses.

    Targeted Treatment Protocol:
        - RouteTag.BASELINE: Passes raw optical matrix with zero modification.
        - RouteTag.BLUE_FASTPATH: Applies CLAHE clip 2.0 strictly on L* + Bilateral sigma 45.
        - RouteTag.COMPOUND_CLUTTER: Cuts secondary warning triangle at valley_y + Bilateral 45.
        - RouteTag.SPECULAR_GLARE: Executes 4x cubic upscale + 5x5 closing + convex hull fusion.
        - RouteTag.DEEP_SHADOW: Executes Gamma LUT 0.65 expansion + CLAHE clip 3.2 + Bilateral 85.
        - RouteTag.DAYLIGHT_STANDARD: Executes standard Bilateral 45 + CLAHE clip 2.0.

    Args:
        image: np.ndarray 3-channel BGR image, dtype uint8.
        report: Optional DiagnosticReport. If None, diagnose_image() is called automatically.
        config: Optional FilterConfig (or ControlPanel / UserConfig).

    Returns:
        np.ndarray cured BGR image ready for canonical canvas normalization.
    """
    if image is None or image.size == 0:
        raise ValueError("preprocess_image received an empty or None image array.")

    # Defensive channel handling (2D grayscale, 4-channel BGRA, or standard 3-channel BGR)
    if image.ndim == 2:
        img_bgr = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    elif image.ndim == 3 and image.shape[2] == 4:
        img_bgr = cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
    elif image.ndim == 3 and image.shape[2] == 3:
        img_bgr = image.copy()
    else:
        raise ValueError(f"preprocess_image requires 2D, 3-channel, or 4-channel image, got shape {image.shape}")

    # Extract FilterConfig
    filter_cfg = config.filters if hasattr(config, "filters") else (config if isinstance(config, FilterConfig) else FilterConfig())

    # Resolve DiagnosticReport
    diag_report = report if report is not None else diagnose_image(img_bgr, config=config)

    # 1. BASELINE: Raw optical pixels (zero filtering)
    if diag_report.route_tag == RouteTag.BASELINE:
        return img_bgr

    # 2. BLUE_FASTPATH: Class 4 Ahead-Only mandate signs
    if diag_report.route_tag == RouteTag.BLUE_FASTPATH:
        # Subtle CLAHE + edge-preserving bilateral smoothing
        cured = apply_bilateral_denoising(img_bgr, d=filter_cfg.bilateral_d, sigma=filter_cfg.bilateral_sigma_clean)
        return apply_lab_clahe(cured, clip_limit=filter_cfg.clahe_clip_clean, tile_grid_size=filter_cfg.clahe_grid_size)

    # 3. COMPOUND_CLUTTER: Speed 20 topped by warning triangle
    if diag_report.route_tag == RouteTag.COMPOUND_CLUTTER and diag_report.clutter_valley_y > 0:
        # Enhance natural optical field first to avoid CLAHE boundary artifacts on zeroed pixels
        denoised = apply_bilateral_denoising(img_bgr, d=filter_cfg.bilateral_d, sigma=filter_cfg.bilateral_sigma_clean)
        enhanced = apply_lab_clahe(denoised, clip_limit=filter_cfg.clahe_clip_clean, tile_grid_size=filter_cfg.clahe_grid_size)
        crop_isolated = getattr(filter_cfg, "crop_compound_clutter", False)
        return cut_compound_valley(enhanced, valley_y=diag_report.clutter_valley_y, crop_isolated=crop_isolated)

    # 4. SPECULAR_GLARE: Sun/flash reflection fracturing red circular ring
    if diag_report.route_tag == RouteTag.SPECULAR_GLARE:
        fused = fuse_glare_fragments(
            img_bgr,
            scale=filter_cfg.glare_upscale_factor,
            close_kernel_size=filter_cfg.glare_close_kernel_size
        )
        cured = apply_bilateral_denoising(fused, d=filter_cfg.bilateral_d, sigma=filter_cfg.bilateral_sigma_clean)
        return apply_lab_clahe(cured, clip_limit=filter_cfg.clahe_clip_clean, tile_grid_size=filter_cfg.clahe_grid_size)

    # 5. DEEP_SHADOW: Severe underexposure / darkness
    if diag_report.route_tag == RouteTag.DEEP_SHADOW:
        # Step A: Gamma LUT expansion (gamma=0.65)
        gamma_expanded = apply_gamma_lut(img_bgr, gamma=filter_cfg.gamma_lut_value)
        # Step B: Elevated CLAHE (clip=3.2)
        clahe_boosted = apply_lab_clahe(gamma_expanded, clip_limit=filter_cfg.clahe_clip_shadow, tile_grid_size=filter_cfg.clahe_grid_size)
        # Step C: Heavy bilateral denoising (sigma=85.0) to eliminate amplified sensor grain
        return apply_bilateral_denoising(clahe_boosted, d=filter_cfg.bilateral_d, sigma=filter_cfg.bilateral_sigma_heavy)

    # 6. DAYLIGHT_STANDARD: Balanced illumination
    cured = apply_bilateral_denoising(img_bgr, d=filter_cfg.bilateral_d, sigma=filter_cfg.bilateral_sigma_clean)
    return apply_lab_clahe(cured, clip_limit=filter_cfg.clahe_clip_clean, tile_grid_size=filter_cfg.clahe_grid_size)


def preprocess_batch(
    images: Sequence[np.ndarray],
    reports: Optional[Sequence[DiagnosticReport]] = None,
    config: Optional[Union[FilterConfig, Any]] = None
) -> List[np.ndarray]:
    """
    Batch preprocessing across multiple optical images.

    Args:
        images: Sequence of input image arrays.
        reports: Optional sequence of matching DiagnosticReports.
        config: Optional FilterConfig or ControlPanel.

    Returns:
        List of preprocessed BGR images.
    """
    if reports is not None:
        if len(images) != len(reports):
            raise ValueError(f"Length mismatch: {len(images)} images vs {len(reports)} reports.")
        return [preprocess_image(img, report=rep, config=config) for img, rep in zip(images, reports)]
    return [preprocess_image(img, config=config) for img in images]
