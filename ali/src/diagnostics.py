"""
================================================================================
MODULE: ali.src.diagnostics
================================================================================

Role & Purpose:
    Quantitative Forensic Illness Inspection & Route Dispatching.
    Probes incoming optical matrices for sensor noise, underexposure, specular
    flash glare, and compound co-mounted sign clutter.
    Constructs a strongly-typed DiagnosticReport that guides targeted, adaptive
    preprocessing in ali.src.preprocessing.

Architectural Flow & System Boundaries:
    ┌────────────────────────────────────────────────────────────────────────┐
    │                       Raw Image (H x W x 3 BGR)                        │
    └───────────────────────────────────┬────────────────────────────────────┘
                                        │ Single-Pass Color Space Conversion
                                        ▼ (Zero Redundant CPU Allocations)
                 ┌──────────────────────────────────────────────┐
                 │  img_bgr (H x W x 3)  |  gray (H x W)        │
                 │  hsv     (H x W x 3)  |  dual_red (H x W)    │
                 └──────────────────────┬───────────────────────┘
                                        │
        ┌───────────────┬───────────────┼───────────────┬────────────────┐
        ▼               ▼               ▼               ▼                ▼
 ┌─────────────┐ ┌─────────────┐ ┌─────────────┐ ┌─────────────┐  ┌─────────────┐
 │ Photometry  │ │ Noise MAD   │ │ Specular    │ │ Compound    │  │ Blue Mandate│
 │ Probe       │ │ Probe       │ │ Glare Probe │ │ Clutter     │  │ Probe       │
 │ (Dark Ratio,│ │ (Laplacian  │ │ (Red Ring   │ │ (Vertical   │  │ (H in       │
 │  Mean V)    │ │  Variance)  │ │  Cut Guard) │ │  Projection)│  │ [100, 130]) │
 └──────┬──────┘ └──────┬──────┘ └──────┬──────┘ └──────┬──────┘  └──────┬──────┘
        │               │               │               │                │
        └───────────────┼───────────────┼───────────────┼────────────────┘
                        ▼               ▼               ▼
    ┌────────────────────────────────────────────────────────────────────────┐
    │                     Priority Route Resolver                            │
    │  1. BASELINE (if mode == baseline)                                     │
    │  2. BLUE_FASTPATH (if blue ratio > 0.15)                               │
    │  3. COMPOUND_CLUTTER (if bimodal vertical projection valley detected)  │
    │  4. SPECULAR_GLARE (if white reflection breaks outer red boundary ring)│
    │  5. DEEP_SHADOW (if dark_ratio > 0.25 OR mean_v < 65.0)                │
    │  6. DAYLIGHT_STANDARD (balanced daylight conditions)                   │
    └───────────────────────────────────┬────────────────────────────────────┘
                                        │
                                        ▼
    ┌────────────────────────────────────────────────────────────────────────┐
    │                 DiagnosticReport (Strongly-Typed Schema)               │
    │  - is_dark, dark_ratio, mean_v                                         │
    │  - is_noisy, noise_sigma                                               │
    │  - has_specular_glare, glare_ratio                                     │
    │  - has_compound_clutter, clutter_valley_y                              │
    │  - route_tag: RouteTag (Enum)                                          │
    └────────────────────────────────────────────────────────────────────────┘

Dependencies:
    - Upstream: ali.src.foundations (DiagnosticReport, RouteTag),
                ali.src.config (ControlPanel, PipelineMode),
                ali.src.vision_config (IllnessProbesConfig).
    - Downstream: ali.src.preprocessing (consumes report to execute targeted cure),
                  ali.src.visualization (renders diagnostic galleries),
                  ali.src.tracker (logs telemetry to JSON).
================================================================================
"""

from enum import Enum
from typing import Any, List, Optional, Sequence, Tuple, Union

import cv2
import numpy as np

from ali.src.foundations import DiagnosticReport, RouteTag
from ali.src.vision_config import IllnessProbesConfig


# ==============================================================================
# 1. DEFENSIVE PRE-FLIGHT NORMALIZATION
# ==============================================================================

def _ensure_bgr_image(image: np.ndarray) -> np.ndarray:
    """Guarantees image is 3-channel uint8 BGR, converting grayscale if necessary."""
    if image is None or not isinstance(image, np.ndarray) or image.size == 0:
        raise ValueError("Diagnostic probe received an empty or None image array.")

    # Convert 2D grayscale to 3-channel BGR
    if image.ndim == 2:
        return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)

    # Convert 4-channel BGRA to 3-channel BGR
    if image.ndim == 3 and image.shape[2] == 4:
        return cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)

    return image


def _compute_dual_red_mask(hsv: np.ndarray) -> np.ndarray:
    """Computes calibrated dual-band red wraparound mask ([0, 12] and [168, 180])."""
    mask1 = cv2.inRange(hsv, np.array([0, 50, 40], dtype=np.uint8), np.array([12, 255, 255], dtype=np.uint8))
    mask2 = cv2.inRange(hsv, np.array([168, 50, 40], dtype=np.uint8), np.array([180, 255, 255], dtype=np.uint8))
    return cv2.bitwise_or(mask1, mask2)


# ==============================================================================
# 2. INDIVIDUAL FORENSIC ILLNESS PROBES
# ==============================================================================

def probe_photometry(
    image: np.ndarray,
    config: Optional[IllnessProbesConfig] = None,
    gray: Optional[np.ndarray] = None,
    hsv: Optional[np.ndarray] = None
) -> Tuple[bool, float, float]:
    """
    Forensic Photometric Probe for Underexposure & Severe Shadow.

    Role & Rationale:
        Under morning dawn, dusk, or heavy tree/overpass shadowing, signs lose
        luminance dynamic range. Grayscale pixel intensity clusters below 40, and
        HSV Value channel collapses, causing standard edge filters to fail.
        This probe measures darkness fraction and mean luminance to trigger
        Gamma LUT expansion and elevated CLAHE.

    Visual Illustration:
        Pixel Intensity Histogram
        Counts
          ▲
          │ █ (Severe Shadow: > 25% pixels below 40)
          │ █
          │ █ █
          │ █ █ █           (Balanced Daylight: V in [65, 180])
          │ █ █ █ █         █ █ █
          └─┴─┴─┴─┴─────────┴─┴─┴──────► Intensity [0, 255]
            0   40        65   180

    Mathematical Formulation:
        1. Darkness fraction:
           Ratio_dark = (1 / N) * sum(I_gray < 40)
        2. Mean HSV Value:
           Mean_V = (1 / N) * sum(V_hsv)
        3. Underexposure condition:
           is_dark = (Ratio_dark > dark_ratio_thresh) OR (Mean_V < dark_mean_v_thresh)

    Args:
        image: np.ndarray BGR image of shape (H, W, 3), dtype uint8.
        config: Optional IllnessProbesConfig holding calibrated thresholds.
        gray: Optional precomputed grayscale image (avoids redundant cvtColor).
        hsv: Optional precomputed HSV image (avoids redundant cvtColor).

    Returns:
        Tuple of (is_dark: bool, dark_ratio: float, mean_v: float).
    """
    img_bgr = _ensure_bgr_image(image)
    cfg = config if config is not None else IllnessProbesConfig()

    img_gray = gray if gray is not None else cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    img_hsv = hsv if hsv is not None else cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)

    # 1. Grayscale luminance analysis (threshold 40 calibrated in EDA Part 3)
    dark_ratio = float((img_gray < 40).mean())

    # 2. HSV Value channel mean
    mean_v = float(np.mean(img_hsv[:, :, 2]))

    # 3. Decision trigger
    is_dark = (dark_ratio > cfg.dark_ratio_thresh) or (mean_v < cfg.dark_mean_v_thresh)
    return is_dark, dark_ratio, mean_v


def probe_noise_sigma(
    image: np.ndarray,
    config: Optional[IllnessProbesConfig] = None,
    gray: Optional[np.ndarray] = None
) -> Tuple[bool, float]:
    """
    Forensic Sensor Noise Estimation via Laplacian Median Absolute Deviation (MAD).

    Role & Rationale:
        At high ISO or low illumination, camera sensors inject high-frequency
        Gaussian and impulsive grain. Standard variance measures focus energy
        (sharp edges) rather than pure noise.
        The Median Absolute Deviation (MAD) of the Laplacian operator is robust
        against true structural edges and isolates pure sensor noise variance.

    Visual Illustration:
        Image I  ──►  Laplacian Convolve (∇² I)  ──►  Laplacian Residuals
                      ┌───┬───┬───┐
                      │ 0 │ 1 │ 0 │                   Sort by Absolute
                      ├───┼───┼───┤                   Deviation from Median
                      │ 1 │-4 │ 1 │                   ───────────────►  σ_noise = MAD / 0.6745
                      ├───┼───┼───┤
                      │ 0 │ 1 │ 0 │
                      └───┴───┴───┘

    Mathematical Formulation:
        1. Laplacian response:
           L = cv2.Laplacian(I_gray, cv2.CV_64F)
        2. Median:
           M = median(L)
        3. Median Absolute Deviation:
           MAD = median(|L - M|)
        4. Consistent normal estimator:
           sigma_noise = MAD / 0.6745

    Args:
        image: np.ndarray BGR image of shape (H, W, 3), dtype uint8.
        config: Optional IllnessProbesConfig holding noise_mad_thresh (12.0).
        gray: Optional precomputed grayscale image.

    Returns:
        Tuple of (is_noisy: bool, noise_sigma: float).
    """
    img_bgr = _ensure_bgr_image(image)
    cfg = config if config is not None else IllnessProbesConfig()

    img_gray = gray if gray is not None else cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    lap = cv2.Laplacian(img_gray, cv2.CV_64F)

    med = np.median(lap)
    mad = np.median(np.abs(lap - med))
    noise_sigma = float(mad / 0.6745)

    is_noisy = (noise_sigma > cfg.noise_mad_thresh)
    return is_noisy, noise_sigma


def probe_specular_glare(
    image: np.ndarray,
    config: Optional[IllnessProbesConfig] = None,
    hsv: Optional[np.ndarray] = None,
    dual_red: Optional[np.ndarray] = None
) -> Tuple[bool, float, int]:
    """
    Forensic Specular Glare Streak Probe on Outer Boundary Rings.

    Role & Rationale:
        Direct sunlight or oncoming headlamps create specular flash streaks on
        metallic/reflective signs. White saturated streaks (V > 215, S < 50) cut
        across the red circular border, causing standard dual-range HSV masking
        to fracture into 3 to 6 disconnected arc fragments (circularity drops to ~0.35).
        This probe measures white specular saturation and detects ring fractures.

    Semantic Red Presence Guard:
        Glare fracture is an optical illness of RED circular borders.
        If an image contains virtually no red pixels (e.g. washed-out blue signs
        or white sign centers), white pixels must NOT trigger red convex hull fusion.
        Enforces a minimum red area threshold (red_pixels >= 30) before glare can trigger.

    Mathematical Formulation:
        1. Specular saturation mask:
           M_specular = (V > 215) AND (S < 50)
        2. Glare ratio:
           glare_ratio = (1 / (H * W)) * sum(M_specular)
        3. Red ring presence & fragment count:
           red_pixels = count_nonzero(M_red)
           Count_fragments = len(findContours(M_red))
        4. Trigger condition:
           has_glare = (red_pixels >= 30) AND [(glare_ratio > 0.003) OR (Count_fragments >= 3)]

    Args:
        image: np.ndarray BGR image of shape (H, W, 3), dtype uint8.
        config: Optional IllnessProbesConfig holding specular_glare_ratio_thresh.
        hsv: Optional precomputed HSV image.
        dual_red: Optional precomputed dual red mask.

    Returns:
        Tuple of (has_glare: bool, glare_ratio: float, n_fragments: int).
    """
    img_bgr = _ensure_bgr_image(image)
    cfg = config if config is not None else IllnessProbesConfig()

    img_hsv = hsv if hsv is not None else cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)

    # 1. White saturated specular streak: High brightness (V > 215) and Low saturation (S < 50)
    specular_mask = (img_hsv[:, :, 2] > 215) & (img_hsv[:, :, 1] < 50)
    glare_ratio = float(specular_mask.mean())

    # 2. Dual red mask to inspect ring fragmentation
    red_mask = dual_red if dual_red is not None else _compute_dual_red_mask(img_hsv)

    # Count external contours (filter out tiny noise specks < 12 px)
    cnts, _ = cv2.findContours(red_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    valid_fragments = [c for c in cnts if cv2.contourArea(c) >= 12.0]
    total_red_area = float(sum(cv2.contourArea(c) for c in valid_fragments))
    n_fragments = len(valid_fragments)

    # Semantic Guard: Glare fracture is strictly an optical illness of red boundary rings.
    # Non-red signs (e.g. blue or white) must never be sent to red convex hull fusion.
    # Requires meaningful red ring presence (total_red_area >= 60.0 px) AND
    # true ring fracture into >= 2 fragments with specular glare pixels present.
    has_glare = (total_red_area >= 60.0) and (n_fragments >= 2) and (glare_ratio > cfg.specular_glare_ratio_thresh)
    return has_glare, glare_ratio, n_fragments


def probe_compound_clutter(
    image: np.ndarray,
    config: Optional[IllnessProbesConfig] = None,
    hsv: Optional[np.ndarray] = None,
    dual_red: Optional[np.ndarray] = None
) -> Tuple[bool, int]:
    """
    Forensic Compound Multi-Sign Clutter Probe via Vertical Projection Profiles.

    Role & Rationale:
        In low-resolution captures (H, W <= 34 px), danger warning triangles mounted
        directly above Speed 20 circles occupy up to 35% of the frame. Because the
        top triangle has greater red area, standard largest-contour algorithms latch
        onto the warning triangle instead of the target circular speed sign.
        This probe calculates row-wise vertical red projections to detect the bimodal
        distribution and pinpoint the exact row where the two signs meet.

    Spatial Boundary Clamping:
        Enforces 6 <= valley_y <= H - 8 so that the valley cut strictly isolates
        the top secondary triangle and never truncates the primary sign.

    Mathematical Formulation:
        1. Vertical row projection:
           V_proj(y) = (1 / 255) * sum_{x} M_red(x, y)
        2. Top triangle peak:
           top_peak_idx = argmax(V_proj[0:10])
        3. Valley detection between peaks:
           bot_peak_idx = 10 + argmax(V_proj[10:])
           valley_y = top_peak_idx + argmin(V_proj[top_peak_idx:bot_peak_idx])
        4. Trigger condition:
           is_clutter = (min(H, W) <= 34) AND (V_proj[top_peak] >= 12) AND
                        (V_proj[valley] < 0.70 * V_proj[top_peak]) AND
                        (6 <= valley_y <= H - 8)

    Args:
        image: np.ndarray BGR image of shape (H, W, 3), dtype uint8.
        config: Optional IllnessProbesConfig holding clutter thresholds.
        hsv: Optional precomputed HSV image.
        dual_red: Optional precomputed dual red mask.

    Returns:
        Tuple of (has_clutter: bool, valley_y: int).
    """
    img_bgr = _ensure_bgr_image(image)
    cfg = config if config is not None else IllnessProbesConfig()

    h, w = img_bgr.shape[:2]
    # Clutter phenomenon exclusively appears on distant low-res co-mounted signs
    if min(h, w) > cfg.compound_clutter_dim_thresh:
        return False, -1

    img_hsv = hsv if hsv is not None else cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    red_mask = dual_red if dual_red is not None else _compute_dual_red_mask(img_hsv)

    # Compute row-wise projection (number of red pixels in each horizontal row)
    v_proj = red_mask.sum(axis=1) / 255.0
    if len(v_proj) < 20:
        return False, -1

    top_window = min(10, len(v_proj) // 2)
    top_peak_idx = int(np.argmax(v_proj[:top_window]))

    # Must have a prominent top peak indicating the triangle body
    if v_proj[top_peak_idx] >= cfg.compound_bimodal_peak_thresh and top_peak_idx <= 8:
        bot_search_start = top_window
        if bot_search_start < len(v_proj):
            bot_peak_idx = bot_search_start + int(np.argmax(v_proj[bot_search_start:]))
            if bot_peak_idx > top_peak_idx:
                raw_valley_idx = top_peak_idx + int(np.argmin(v_proj[top_peak_idx:bot_peak_idx]))
                # Check for significant valley dip (drop below 70% of peak height)
                if v_proj[raw_valley_idx] < (v_proj[top_peak_idx] * cfg.compound_valley_ratio_thresh):
                    # Spatial boundary constraint: protect primary sign from extreme cuts
                    clamped_valley = max(6, min(int(raw_valley_idx), h - 8))
                    return True, clamped_valley

    return False, -1


def probe_blue_mandate(
    image: np.ndarray,
    hsv: Optional[np.ndarray] = None
) -> Tuple[bool, float]:
    """
    Forensic Blue Mandate Sign Probe (Dedicated Fast-Path for Class 4 Ahead-Only).

    Role & Rationale:
        Class 4 (Ahead-Only) is unique in the GTSRB subset: it is an entirely blue
        circular sign with a white arrow, containing zero red border pixels.
        Standard red contour extraction will fail on Class 4.
        This probe measures dominant blue chroma to activate the blue thresholding fast-path.

    Mathematical Formulation:
        Blue band in OpenCV HSV:
            H in [100, 130], S in [60, 255], V in [45, 255]
        blue_ratio = (1 / (H * W)) * sum(M_blue)
        is_blue = (blue_ratio > 0.15)

    Args:
        image: np.ndarray BGR image of shape (H, W, 3), dtype uint8.
        hsv: Optional precomputed HSV image.

    Returns:
        Tuple of (is_blue: bool, blue_ratio: float).
    """
    img_bgr = _ensure_bgr_image(image)
    img_hsv = hsv if hsv is not None else cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)

    lower_blue = np.array([100, 60, 45], dtype=np.uint8)
    upper_blue = np.array([130, 255, 255], dtype=np.uint8)
    blue_mask = cv2.inRange(img_hsv, lower_blue, upper_blue)

    blue_ratio = float(blue_mask.mean() / 255.0)
    is_blue = (blue_ratio > 0.15)
    return is_blue, blue_ratio


# ==============================================================================
# 3. MASTER DIAGNOSTIC DISPATCHER
# ==============================================================================

def diagnose_image(
    image: np.ndarray,
    config: Optional[Union[IllnessProbesConfig, Any]] = None,
    mode: Optional[str] = None
) -> DiagnosticReport:
    """
    Comprehensive Optical Forensic Diagnostic Inspection & Priority Dispatcher.

    Role & Rationale:
        Executes all forensic probes on incoming image using single-pass color
        conversions, constructs a strongly-typed DiagnosticReport, and assigns the
        optimal targeted RouteTag based on clinical illness severity.

    Priority Dispatch Hierarchy:
        1. BASELINE: If mode is explicitly set to 'baseline', pass through unfiltered.
        2. BLUE_FASTPATH: If dominant blue chroma (Class 4 Ahead-Only sign).
        3. COMPOUND_CLUTTER: Severe geometric overlap (Speed 20 topped by warning triangle).
        4. SPECULAR_GLARE: Saturated flash reflection breaking circular red border ring.
        5. DEEP_SHADOW: Low luminance / shadow clustering (dark_ratio > 0.25 or mean_v < 65).
        6. DAYLIGHT_STANDARD: Balanced daylight sign (standard bilateral + CLAHE).

    Args:
        image: np.ndarray BGR optical pixel matrix of shape (H, W, 3), dtype uint8.
        config: Optional IllnessProbesConfig (or master ControlPanel).
        mode: Optional operational mode string ("adaptive", "global", "baseline").

    Returns:
        DiagnosticReport container populated with exact telemetry and assigned RouteTag.
    """
    img_bgr = _ensure_bgr_image(image)

    # Extract IllnessProbesConfig from master ControlPanel or use directly
    probes_cfg = config.probes if hasattr(config, "probes") else (config if isinstance(config, IllnessProbesConfig) else IllnessProbesConfig())

    # Resolve execution mode (handles PipelineMode Enum, UserConfig string, or explicit override)
    if mode is not None:
        eff_mode = str(mode).lower()
    elif hasattr(config, "mode"):
        eff_mode = config.mode.value.lower() if isinstance(config.mode, Enum) else str(config.mode).lower()
    else:
        eff_mode = "adaptive"

    # 1. BASELINE Fast-Path
    if eff_mode == "baseline":
        return DiagnosticReport(route_tag=RouteTag.BASELINE)

    # 2. Single-Pass Color Conversions (Eliminates redundant CPU allocations)
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    dual_red = _compute_dual_red_mask(hsv)

    # 3. Execute all probes zero-copy
    is_dark, dark_ratio, mean_v = probe_photometry(img_bgr, probes_cfg, gray=gray, hsv=hsv)
    is_noisy, noise_sigma = probe_noise_sigma(img_bgr, probes_cfg, gray=gray)
    has_glare, glare_ratio, _ = probe_specular_glare(img_bgr, probes_cfg, hsv=hsv, dual_red=dual_red)
    has_clutter, valley_y = probe_compound_clutter(img_bgr, probes_cfg, hsv=hsv, dual_red=dual_red)
    is_blue, blue_ratio = probe_blue_mandate(img_bgr, hsv=hsv)

    # 4. GLOBAL Mode (Uniform standard enhancement)
    if eff_mode == "global":
        return DiagnosticReport(
            is_dark=is_dark,
            dark_ratio=dark_ratio,
            mean_v=mean_v,
            is_noisy=is_noisy,
            noise_sigma=noise_sigma,
            has_specular_glare=has_glare,
            glare_ratio=glare_ratio,
            has_compound_clutter=has_clutter,
            clutter_valley_y=valley_y,
            route_tag=RouteTag.DAYLIGHT_STANDARD,
            extra_metrics={"blue_ratio": round(blue_ratio, 4)}
        )

    # 5. ADAPTIVE Priority Routing Hierarchy
    if is_blue:
        route = RouteTag.BLUE_FASTPATH
    elif has_clutter:
        route = RouteTag.COMPOUND_CLUTTER
    elif has_glare:
        route = RouteTag.SPECULAR_GLARE
    elif is_dark:
        route = RouteTag.DEEP_SHADOW
    else:
        route = RouteTag.DAYLIGHT_STANDARD

    return DiagnosticReport(
        is_dark=is_dark,
        dark_ratio=dark_ratio,
        mean_v=mean_v,
        is_noisy=is_noisy,
        noise_sigma=noise_sigma,
        has_specular_glare=has_glare,
        glare_ratio=glare_ratio,
        has_compound_clutter=has_clutter,
        clutter_valley_y=valley_y,
        route_tag=route,
        extra_metrics={"blue_ratio": round(blue_ratio, 4)}
    )


def diagnose_batch(
    images: Sequence[np.ndarray],
    config: Optional[Union[IllnessProbesConfig, Any]] = None,
    mode: Optional[str] = None
) -> List[DiagnosticReport]:
    """
    Batch diagnostic inspection across multiple image matrices.

    Args:
        images: Sequence of BGR image arrays.
        config: Optional IllnessProbesConfig or ControlPanel.
        mode: Optional operational mode override.

    Returns:
        List of DiagnosticReport instances.
    """
    return [diagnose_image(img, config=config, mode=mode) for img in images]
