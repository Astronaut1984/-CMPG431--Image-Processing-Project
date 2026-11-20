"""
================================================================================
UNIT TESTS: ali.tests.test_preprocessing
================================================================================

Automated regression suite verifying Calibrated Preprocessing & Targeted Cures:
- Fast Gamma expansion via 256-element Look-Up Table (LUT)
- CIE LAB L* CLAHE contrast equalization
- Edge-preserving bilateral denoising
- Abdallah's normalized chromatic redness map
- Dual-band HSV red wraparound & blue mandate masking
- Specular glare convex hull ring fusion
- Compound multi-sign vertical projection valley cut
- Master preprocess_image routing across all 6 RouteTags
- Batch preprocessing execution
================================================================================
"""

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import cv2
import numpy as np

from ali.src.config import ControlPanel
from ali.src.foundations import DiagnosticReport, RouteTag, safe_read_image
from ali.src.preprocessing import (
    apply_bilateral_denoising,
    apply_gamma_lut,
    apply_lab_clahe,
    compute_chromatic_redness,
    create_blue_mask,
    create_dual_red_mask,
    cut_compound_mask,
    cut_compound_valley,
    fuse_glare_fragments,
    fuse_glare_mask,
    preprocess_batch,
    preprocess_image,
)
from ali.src.vision_config import FilterConfig


def test_apply_gamma_lut():
    # Input dark image with pixel value 20
    dark_img = np.full((32, 32, 3), 20, dtype=np.uint8)
    expanded = apply_gamma_lut(dark_img, gamma=0.65)
    assert expanded.shape == dark_img.shape
    assert expanded.dtype == np.uint8
    # Gamma 0.65 expands dark tones: 20 -> ~49 (+145% luminance boost)
    assert expanded[0, 0, 0] >= 48

    # Boundary values must be preserved
    black_white = np.array([[[0, 255, 128]]], dtype=np.uint8)
    out_bw = apply_gamma_lut(black_white, gamma=0.65)
    assert out_bw[0, 0, 0] == 0
    assert out_bw[0, 0, 1] == 255


def test_apply_lab_clahe():
    # 3-channel BGR image
    img = np.ones((48, 48, 3), dtype=np.uint8) * 100
    clahe_out = apply_lab_clahe(img, clip_limit=2.0)
    assert clahe_out.shape == (48, 48, 3)
    assert clahe_out.dtype == np.uint8

    # 2D Grayscale image
    gray = np.ones((48, 48), dtype=np.uint8) * 100
    clahe_gray = apply_lab_clahe(gray, clip_limit=2.0)
    assert clahe_gray.shape == (48, 48)
    assert clahe_gray.dtype == np.uint8


def test_apply_bilateral_denoising():
    clean = np.ones((32, 32, 3), dtype=np.uint8) * 128
    denoised = apply_bilateral_denoising(clean, d=5, sigma=45.0)
    assert denoised.shape == clean.shape
    assert denoised.dtype == np.uint8
    assert np.all(denoised == 128)


def test_compute_chromatic_redness():
    # Pure red BGR (0, 0, 255) -> Redness should be saturated (255)
    pure_red = np.zeros((10, 10, 3), dtype=np.uint8)
    pure_red[:, :, 2] = 255
    redness = compute_chromatic_redness(pure_red)
    assert redness.shape == (10, 10)
    assert np.all(redness > 240)

    # Pure blue BGR (255, 0, 0) -> Redness must be 0
    pure_blue = np.zeros((10, 10, 3), dtype=np.uint8)
    pure_blue[:, :, 0] = 255
    redness_blue = compute_chromatic_redness(pure_blue)
    assert np.all(redness_blue == 0)

    # Pure green BGR (0, 255, 0) -> Redness must be 0
    pure_green = np.zeros((10, 10, 3), dtype=np.uint8)
    pure_green[:, :, 1] = 255
    assert np.all(compute_chromatic_redness(pure_green) == 0)

    # Dark crimson (5, 5, 40) under severe shadow -> Illumination invariance check
    dark_crimson = np.zeros((10, 10, 3), dtype=np.uint8)
    dark_crimson[:, :, 0] = 5
    dark_crimson[:, :, 1] = 5
    dark_crimson[:, :, 2] = 40
    # (40 - 5) / (40 + 5 + 5 + 1) * 3 = 35 / 51 * 3 = 2.05 -> saturated to 255
    redness_dark = compute_chromatic_redness(dark_crimson)
    assert np.all(redness_dark > 240)


def test_create_dual_red_mask():
    hsv = np.zeros((20, 20, 3), dtype=np.uint8)
    # Top half: Warm Orange-Red (H=5, S=200, V=200)
    hsv[:10, :, 0] = 5
    hsv[:10, :, 1] = 200
    hsv[:10, :, 2] = 200
    # Bottom half: Crimson-Red (H=175, S=200, V=200)
    hsv[10:, :, 0] = 175
    hsv[10:, :, 1] = 200
    hsv[10:, :, 2] = 200

    bgr = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
    mask = create_dual_red_mask(bgr)
    assert mask.shape == (20, 20)
    # Both bands must be captured
    assert np.all(mask == 255)


def test_create_blue_mask():
    hsv = np.zeros((20, 20, 3), dtype=np.uint8)
    # Blue mandate (H=115, S=200, V=200)
    hsv[:, :, 0] = 115
    hsv[:, :, 1] = 200
    hsv[:, :, 2] = 200
    bgr = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
    blue_mask = create_blue_mask(bgr)
    assert np.all(blue_mask == 255)


def test_fuse_glare_fragments():
    # Create synthetic Speed 30 sign with outer red ring, inner white plate, and black digits
    img = np.full((64, 64, 3), 100, dtype=np.uint8)
    cv2.circle(img, (32, 32), 28, (30, 30, 200), -1)  # Red outer ring
    cv2.circle(img, (32, 32), 20, (240, 240, 240), -1)  # White inner face
    cv2.putText(img, "30", (16, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2)
    # Cut top border with white specular glare streak
    img[4:10, 28:36] = (250, 250, 250)

    cured = fuse_glare_fragments(img)
    assert cured.shape == img.shape
    assert cured.dtype == np.uint8

    # Annular protection check: Verify that inner white plate pixels were NOT painted red!
    inner_white_mask = (img[:, :, 0] > 200) & (img[:, :, 1] > 200) & (img[:, :, 2] > 200)
    # In inner region (center circle radius 16), pixels must remain pure white
    Y, X = np.ogrid[:64, :64]
    inner_disk = (np.sqrt((X - 32) ** 2 + (Y - 32) ** 2) < 16) & inner_white_mask
    assert np.all(cured[inner_disk, 0] > 200)  # Blue channel stays high (white)
    assert np.all(cured[inner_disk, 1] > 200)  # Green channel stays high (white)


def test_fuse_glare_mask():
    # Create circular mask broken into 3 fragments by a horizontal streak
    mask = np.zeros((48, 48), dtype=np.uint8)
    cv2.circle(mask, (24, 24), 20, 255, 3)
    # Cut streak through middle
    mask[22:26, :] = 0

    cnts_broken, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    assert len(cnts_broken) >= 2  # Disconnected fragments

    fused = fuse_glare_mask(mask)
    assert fused.shape == (48, 48)
    assert fused.dtype == np.uint8
    cnts_fused, _ = cv2.findContours(fused, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    assert len(cnts_fused) == 1  # Successfully unified into single closed contour


def test_cut_compound_valley():
    img = np.ones((30, 30, 3), dtype=np.uint8) * 100

    # 1. Zero-out mode (preserves original dimensions)
    cured_zeroed = cut_compound_valley(img, valley_y=10, crop_isolated=False)
    assert cured_zeroed.shape == (30, 30, 3)
    assert np.all(cured_zeroed[:10, :] == 0)
    assert np.all(cured_zeroed[10:, :] == 100)

    # 2. Crop mode (crops ROI so isotropic scaling can center sign)
    cured_cropped = cut_compound_valley(img, valley_y=10, crop_isolated=True)
    assert cured_cropped.shape == (20, 30, 3)
    assert np.all(cured_cropped == 100)


def test_cut_compound_mask():
    mask = np.ones((30, 30), dtype=np.uint8) * 255

    # Zero-out mode
    m_zeroed = cut_compound_mask(mask, valley_y=12, crop_isolated=False)
    assert m_zeroed.shape == (30, 30)
    assert np.all(m_zeroed[:12, :] == 0)
    assert np.all(m_zeroed[12:, :] == 255)

    # Crop mode
    m_cropped = cut_compound_mask(mask, valley_y=12, crop_isolated=True)
    assert m_cropped.shape == (18, 30)
    assert np.all(m_cropped == 255)


def test_preprocess_image_routes():
    img = np.ones((48, 48, 3), dtype=np.uint8) * 128

    # 1. BASELINE route
    rep_baseline = DiagnosticReport(route_tag=RouteTag.BASELINE)
    out_baseline = preprocess_image(img, report=rep_baseline)
    assert np.array_equal(out_baseline, img)

    # 2. BLUE_FASTPATH route
    rep_blue = DiagnosticReport(route_tag=RouteTag.BLUE_FASTPATH)
    out_blue = preprocess_image(img, report=rep_blue)
    assert out_blue.shape == (48, 48, 3)

    # 3. COMPOUND_CLUTTER route
    rep_clutter = DiagnosticReport(route_tag=RouteTag.COMPOUND_CLUTTER, has_compound_clutter=True, clutter_valley_y=12)
    out_clutter = preprocess_image(img, report=rep_clutter)
    assert np.all(out_clutter[:12, :] == 0)

    # 4. DEEP_SHADOW route
    dark_img = np.full((48, 48, 3), 20, dtype=np.uint8)
    rep_shadow = DiagnosticReport(route_tag=RouteTag.DEEP_SHADOW, is_dark=True, dark_ratio=0.8)
    out_shadow = preprocess_image(dark_img, report=rep_shadow)
    # Must be luminance expanded
    assert out_shadow.mean() > dark_img.mean()

    # 5. DAYLIGHT_STANDARD route
    rep_daylight = DiagnosticReport(route_tag=RouteTag.DAYLIGHT_STANDARD)
    out_daylight = preprocess_image(img, report=rep_daylight)
    assert out_daylight.shape == (48, 48, 3)

    # 6. Defensive 4-channel BGRA input test
    bgra_img = np.ones((48, 48, 4), dtype=np.uint8) * 128
    out_bgra = preprocess_image(bgra_img, report=rep_daylight)
    assert out_bgra.shape == (48, 48, 3)


def test_preprocess_batch():
    img1 = np.full((32, 32, 3), 20, dtype=np.uint8)
    img2 = np.full((32, 32, 3), 128, dtype=np.uint8)
    batch_out = preprocess_batch([img1, img2])
    assert len(batch_out) == 2
    assert batch_out[0].shape == (32, 32, 3)
    assert batch_out[1].shape == (32, 32, 3)


def test_real_gtsrb_preprocessing():
    # Test real Class 0 image
    img_real = safe_read_image("data_set/0/00000_00000_00000.png")
    assert img_real is not None
    cured_real = preprocess_image(img_real)
    assert cured_real is not None
    assert cured_real.shape == img_real.shape
    assert cured_real.dtype == np.uint8


if __name__ == "__main__":
    test_apply_gamma_lut()
    test_apply_lab_clahe()
    test_apply_bilateral_denoising()
    test_compute_chromatic_redness()
    test_create_dual_red_mask()
    test_create_blue_mask()
    test_fuse_glare_fragments()
    test_fuse_glare_mask()
    test_cut_compound_valley()
    test_cut_compound_mask()
    test_preprocess_image_routes()
    test_preprocess_batch()
    test_real_gtsrb_preprocessing()
    print("All Preprocessing unit tests passed successfully!")
