"""
================================================================================
TEST SUITE: ali/tests/test_option_a.py
================================================================================

Role & Purpose:
    Unit and regression tests for Option A enhancements:
    1. SpatialDiscColorExtractor (6-D invariant color ratio descriptor).
    2. apply_pitch_black_gamma (Selective darkness auto-scaler for mean V < 40).
    3. Integration into CombinedFeatureExtractor (4,998 total dimensions with LBP).
    4. Two-way symmetry between ControlPanel, UserConfig, and serialization.
================================================================================
"""

import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import cv2
import numpy as np

from ali.src.config import ControlPanel, FeatureConfig
from ali.src.features import CombinedFeatureExtractor, SpatialDiscColorExtractor
from ali.src.preprocessing import apply_pitch_black_gamma
from ali.src.user_config import UserConfig


class TestOptionAEnhancements(unittest.TestCase):
    """Verifies Spatial Disc Color Extractor and Selective Darkness Gamma."""

    def setUp(self) -> None:
        # Create 48x48 synthetic test canvases
        self.canvas_size = (48, 48)

        # 1. Speed 30 dummy: Outer red ring, white interior
        self.img_speed30 = np.full((48, 48, 3), 240, dtype=np.uint8)  # White background
        cv2.circle(self.img_speed30, (24, 24), 20, (30, 30, 220), 4)  # Outer red ring

        # 2. No Heavy Trucks dummy: Outer red ring, red truck in center
        self.img_truck = np.full((48, 48, 3), 240, dtype=np.uint8)
        cv2.circle(self.img_truck, (24, 24), 20, (30, 30, 220), 4)  # Outer red ring
        cv2.rectangle(self.img_truck, (18, 20), (30, 28), (30, 30, 220), -1)  # Red inner truck

        # 3. Ahead Only dummy: Solid blue disc
        self.img_blue = np.zeros((48, 48, 3), dtype=np.uint8)
        cv2.circle(self.img_blue, (24, 24), 20, (220, 100, 30), -1)  # Solid blue disc

    def test_spatial_disc_extractor_dimension_and_dtype(self) -> None:
        """SpatialDiscColorExtractor must have feature_dim=6 and produce finite float32."""
        ext = SpatialDiscColorExtractor()
        self.assertEqual(ext.feature_dim, 6)
        self.assertEqual(ext.feature_name, "spatial_disc_color")

        feat = ext.extract(self.img_speed30)
        self.assertEqual(feat.shape, (6,))
        self.assertEqual(feat.dtype, np.float32)
        self.assertTrue(np.isfinite(feat).all())

    def test_spatial_disc_discriminative_power(self) -> None:
        """Speed 30 inner red ratio must be zero while No Trucks inner red ratio must be > 0."""
        ext = SpatialDiscColorExtractor()
        feat_speed = ext.extract(self.img_speed30)
        feat_truck = ext.extract(self.img_truck)

        # Index 0: inner_red_ratio
        inner_red_speed = feat_speed[0]
        inner_red_truck = feat_truck[0]

        self.assertAlmostEqual(inner_red_speed, 0.0, places=3)
        self.assertGreater(inner_red_truck, 0.05)

        # Index 2: inner_blue_ratio (must be high for ahead-only)
        feat_blue = ext.extract(self.img_blue)
        self.assertGreater(feat_blue[2], 0.20)

    def test_pitch_black_gamma_preserves_daylight(self) -> None:
        """Daylight images (mean V >= 40) must be 100% untouched."""
        daylight_img = np.full((48, 48, 3), 120, dtype=np.uint8)
        cured = apply_pitch_black_gamma(daylight_img, threshold=40.0)
        self.assertTrue(np.array_equal(daylight_img, cured))

    def test_pitch_black_gamma_lifts_deep_shadows(self) -> None:
        """Dark images (mean V < 40) must have their luminance boosted."""
        dark_img = np.full((48, 48, 3), 15, dtype=np.uint8)
        cured = apply_pitch_black_gamma(dark_img, threshold=40.0)
        mean_dark = float(np.mean(dark_img))
        mean_cured = float(np.mean(cured))
        self.assertGreater(mean_cured, mean_dark)

    def test_combined_feature_extractor_with_option_a(self) -> None:
        """Option A with LBP (4,992 + 6) must yield exactly 4,998 dimensions."""
        cp = ControlPanel()
        cp.features.use_lbp = True
        cp.use_spatial_disc_color = True

        self.assertEqual(cp.features.expected_total_dim(), 4998)
        ext = CombinedFeatureExtractor(cp)
        self.assertEqual(ext.feature_dim, 4998)

        feat = ext.extract(self.img_speed30)
        self.assertEqual(feat.shape, (4998,))
        self.assertTrue(np.isfinite(feat).all())

    def test_control_panel_and_user_config_symmetry(self) -> None:
        """ControlPanel and UserConfig two-way symmetry for use_spatial_disc_color."""
        uc = UserConfig(use_spatial_disc_color=True)
        cp = ControlPanel.from_user_config(uc)
        self.assertTrue(cp.use_spatial_disc_color)

        uc_back = cp.to_user_config()
        self.assertTrue(uc_back.use_spatial_disc_color)

        # JSON dictionary roundtrip
        d = cp.to_dict()
        cp_rebuilt = ControlPanel.from_dict(d)
        self.assertTrue(cp_rebuilt.use_spatial_disc_color)


if __name__ == "__main__":
    unittest.main()

