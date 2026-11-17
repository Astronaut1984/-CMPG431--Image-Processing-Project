"""
================================================================================
UNIT TESTS: ali.tests.test_diagnostics
================================================================================

Automated regression suite verifying Forensic Optical Illness Probes:
- Real GTSRB dataset diagnosis (Class 0, 1, 2, 3, 4)
- Blue Mandate detection on Class 4 Ahead-Only signs
- Controlled synthetic illness cases (deep shadow, sensor noise, glare, clutter)
- Defensive conversion for 2D grayscale and 4-channel inputs
- Priority routing resolution (BASELINE, BLUE, CLUTTER, GLARE, SHADOW, DAYLIGHT)
- Batch diagnostic dispatching
================================================================================
"""

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import cv2
import numpy as np

from ali.src.config import ControlPanel, PipelineMode
from ali.src.diagnostics import (
    diagnose_batch,
    diagnose_image,
    probe_blue_mandate,
    probe_compound_clutter,
    probe_noise_sigma,
    probe_photometry,
    probe_specular_glare,
)
from ali.src.foundations import DiagnosticReport, RouteTag, safe_read_image
from ali.src.vision_config import IllnessProbesConfig


def test_real_gtsrb_images():
    # Test Class 0 (Speed 20)
    img_cls0 = safe_read_image("data_set/0/00000_00000_00000.png")
    assert img_cls0 is not None
    rep0 = diagnose_image(img_cls0)
    assert isinstance(rep0, DiagnosticReport)
    assert isinstance(rep0.route_tag, RouteTag)

    # Test Class 4 (Blue Ahead-Only Mandate)
    # Frame 10 has full blue chroma -> triggers BLUE_FASTPATH
    img_cls4_clean = safe_read_image("data_set/4/00035_00000_00010.png")
    assert img_cls4_clean is not None
    rep4_clean = diagnose_image(img_cls4_clean)
    assert rep4_clean.route_tag == RouteTag.BLUE_FASTPATH
    assert rep4_clean.extra_metrics["blue_ratio"] > 0.15

    # Test Class 1 (Speed 30 with specular glare cutting red ring)
    img_cls1_glare = safe_read_image("data_set/1/00001_00000_00000.png")
    assert img_cls1_glare is not None
    rep1_glare = diagnose_image(img_cls1_glare)
    assert rep1_glare.has_specular_glare is True
    assert rep1_glare.route_tag == RouteTag.SPECULAR_GLARE


def test_probe_photometry_synthetic():
    # Clean daylight image
    clean = np.ones((48, 48, 3), dtype=np.uint8) * 128
    is_dark, dark_ratio, mean_v = probe_photometry(clean)
    assert not is_dark
    assert dark_ratio == 0.0
    assert mean_v == 128.0

    # Deep shadow image (dark pixels < 40)
    shadow = np.ones((48, 48, 3), dtype=np.uint8) * 20
    is_dark, dark_ratio, mean_v = probe_photometry(shadow)
    assert is_dark
    assert dark_ratio == 1.0
    assert mean_v == 20.0

    rep = diagnose_image(shadow)
    assert rep.is_dark is True
    assert rep.route_tag == RouteTag.DEEP_SHADOW


def test_probe_noise_sigma_synthetic():
    # Clean smooth image (MAD ~ 0)
    clean = np.ones((48, 48, 3), dtype=np.uint8) * 100
    is_noisy, sigma = probe_noise_sigma(clean)
    assert not is_noisy
    assert sigma == 0.0

    # High-frequency Gaussian sensor noise
    np.random.seed(42)
    noise = np.random.normal(0, 30, (48, 48, 3))
    noisy_img = np.clip(clean.astype(float) + noise, 0, 255).astype(np.uint8)
    is_noisy, sigma = probe_noise_sigma(noisy_img)
    assert is_noisy
    assert sigma > 12.0  # Above noise_mad_thresh (12.0)


def test_probe_specular_glare_synthetic():
    # Create image with red border cut by white specular streak (V > 215, S < 50)
    hsv = np.zeros((48, 48, 3), dtype=np.uint8)
    # Background red
    hsv[:, :, 0] = 5    # Hue red
    hsv[:, :, 1] = 200  # Saturation
    hsv[:, :, 2] = 180  # Value
    # Add white specular streak across middle rows
    hsv[20:25, :, 0] = 0
    hsv[20:25, :, 1] = 10   # Very low saturation
    hsv[20:25, :, 2] = 240  # Saturated brightness

    bgr = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
    has_glare, glare_ratio, _ = probe_specular_glare(bgr)
    assert has_glare
    assert glare_ratio > 0.003

    rep = diagnose_image(bgr)
    assert rep.has_specular_glare is True
    assert rep.route_tag == RouteTag.SPECULAR_GLARE


def test_probe_compound_clutter_synthetic():
    # Low-resolution 30x30 image with top triangle and bottom circle
    hsv = np.zeros((30, 30, 3), dtype=np.uint8)
    # Background asphalt
    hsv[:, :, 2] = 50

    # Top peak (warning triangle body at rows 2..7)
    hsv[2:8, 5:25, 0] = 5
    hsv[2:8, 5:25, 1] = 180
    hsv[2:8, 5:25, 2] = 200

    # Valley gap at row 9..10 (zero red)

    # Bottom peak (speed circle at rows 12..25)
    hsv[12:26, 6:24, 0] = 5
    hsv[12:26, 6:24, 1] = 180
    hsv[12:26, 6:24, 2] = 200

    bgr = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
    has_clutter, valley_y = probe_compound_clutter(bgr)
    assert has_clutter
    assert 8 <= valley_y <= 12

    rep = diagnose_image(bgr)
    assert rep.has_compound_clutter is True
    assert rep.clutter_valley_y == valley_y
    assert rep.route_tag == RouteTag.COMPOUND_CLUTTER


def test_operational_mode_overrides():
    img = np.ones((48, 48, 3), dtype=np.uint8) * 128

    # Baseline override
    rep_baseline = diagnose_image(img, mode="baseline")
    assert rep_baseline.route_tag == RouteTag.BASELINE

    # Global override
    rep_global = diagnose_image(img, mode="global")
    assert rep_global.route_tag == RouteTag.DAYLIGHT_STANDARD

    # Direct UserConfig input test
    from ali.src.user_config import UserConfig
    uc_baseline = UserConfig(mode="baseline")
    rep_uc = diagnose_image(img, config=uc_baseline)
    assert rep_uc.route_tag == RouteTag.BASELINE

    uc_global = UserConfig(mode="global")
    rep_uc_global = diagnose_image(img, config=uc_global)
    assert rep_uc_global.route_tag == RouteTag.DAYLIGHT_STANDARD


def test_defensive_channel_handling():
    # 2D Grayscale image
    gray = np.ones((48, 48), dtype=np.uint8) * 100
    rep_gray = diagnose_image(gray)
    assert isinstance(rep_gray, DiagnosticReport)

    # 4-channel BGRA image
    bgra = np.ones((48, 48, 4), dtype=np.uint8) * 100
    rep_bgra = diagnose_image(bgra)
    assert isinstance(rep_bgra, DiagnosticReport)


def test_diagnose_batch():
    img1 = np.ones((48, 48, 3), dtype=np.uint8) * 20   # shadow
    img2 = np.ones((48, 48, 3), dtype=np.uint8) * 128  # daylight
    reports = diagnose_batch([img1, img2])
    assert len(reports) == 2
    assert reports[0].route_tag == RouteTag.DEEP_SHADOW
    assert reports[1].route_tag == RouteTag.DAYLIGHT_STANDARD


if __name__ == "__main__":
    test_real_gtsrb_images()
    test_probe_photometry_synthetic()
    test_probe_noise_sigma_synthetic()
    test_probe_specular_glare_synthetic()
    test_probe_compound_clutter_synthetic()
    test_operational_mode_overrides()
    test_defensive_channel_handling()
    test_diagnose_batch()
    print("All Diagnostics & Probes unit tests passed successfully!")
