"""
================================================================================
TEST SUITE: ali/tests/test_augmentation.py
================================================================================

Role & Purpose:
    Unit and integration tests for data augmentation and multi-scale feature switches.
    Verifies:
    1. Default switch behavior (augmentation is disabled by default).
    2. Zero distortion when disabled (identity mapping).
    3. Output integrity of individual synthetic perturbations.
    4. Two-way symmetry between ControlPanel and UserConfig.
    5. Signature changes for disk cache partitioning.
    6. FineScaleHOGExtractor feature dimensionality contracts.
================================================================================
"""

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import unittest
import numpy as np

from ali.src.augmentation import (
    AugmentationConfig,
    apply_geometric_jitter,
    apply_soft_glare,
    apply_subtle_noise,
    apply_uneven_light,
    augment_image,
    simulate_low_res,
)
from ali.src.config import ControlPanel, FeatureConfig
from ali.src.features import CombinedFeatureExtractor, FineScaleHOGExtractor
from ali.src.user_config import UserConfig


class TestAugmentationEngine(unittest.TestCase):
    """Tests synthetic defect generation functions and configuration contracts."""

    def setUp(self) -> None:
        self.rng = np.random.default_rng(42)
        # Create a synthetic 48x48 test pattern (BGR)
        self.test_img = np.zeros((48, 48, 3), dtype=np.uint8)
        self.test_img[10:38, 10:38] = [255, 255, 255]  # White central disc
        self.test_img[18:30, 22:26] = [0, 0, 0]        # Black vertical stroke

    def test_default_config_disabled(self) -> None:
        """Augmentation must be disabled by default to preserve baseline reproduction."""
        cfg = AugmentationConfig()
        self.assertFalse(cfg.enabled)
        self.assertEqual(cfg.copies_per_image, 1)
        self.assertTrue(cfg.symmetric)

    def test_disabled_returns_identical_image(self) -> None:
        """When disabled, augment_image must return identical pixel values."""
        cfg = AugmentationConfig(enabled=False)
        out = augment_image(self.test_img, config=cfg)
        np.testing.assert_array_equal(out, self.test_img)

    def test_individual_perturbations_integrity(self) -> None:
        """Each defect function must return a valid uint8 image of the same shape."""
        # 1. Low resolution simulation
        low_res = simulate_low_res(self.test_img, self.rng, min_dim=20, max_dim=24)
        self.assertEqual(low_res.shape, self.test_img.shape)
        self.assertEqual(low_res.dtype, np.uint8)

        # 2. Geometric jitter
        jittered = apply_geometric_jitter(self.test_img, self.rng, max_angle=6.0)
        self.assertEqual(jittered.shape, self.test_img.shape)
        self.assertEqual(jittered.dtype, np.uint8)

        # 3. Illumination ramp
        light = apply_uneven_light(self.test_img, self.rng)
        self.assertEqual(light.shape, self.test_img.shape)
        self.assertEqual(light.dtype, np.uint8)

        # 4. Specular glare
        glare = apply_soft_glare(self.test_img, self.rng)
        self.assertEqual(glare.shape, self.test_img.shape)
        self.assertEqual(glare.dtype, np.uint8)

        # 5. Sensor noise
        noise = apply_subtle_noise(self.test_img, self.rng)
        self.assertEqual(noise.shape, self.test_img.shape)
        self.assertEqual(noise.dtype, np.uint8)

    def test_enabled_produces_modified_valid_image(self) -> None:
        """When enabled with p=1.0, augment_image must produce a modified uint8 image."""
        cfg = AugmentationConfig(
            enabled=True,
            p_low_res=1.0,
            p_jitter=1.0,
            p_lighting=1.0,
            p_glare=1.0,
            p_noise=1.0,
            random_seed=42
        )
        out = augment_image(self.test_img, config=cfg)
        self.assertEqual(out.shape, self.test_img.shape)
        self.assertEqual(out.dtype, np.uint8)
        self.assertTrue(np.isfinite(out).all())
        # Should not be identical to original due to noise and lighting
        self.assertFalse(np.array_equal(out, self.test_img))


class TestControlPanelSwitches(unittest.TestCase):
    """Tests switches and two-way serialization on ControlPanel and UserConfig."""

    def test_control_panel_properties(self) -> None:
        """ControlPanel convenience properties must allow toggling switches directly."""
        cp = ControlPanel()
        self.assertFalse(cp.enable_augmentation)
        self.assertFalse(cp.use_multiscale_hog)

        # Toggle augmentation
        cp.enable_augmentation = True
        self.assertTrue(cp.enable_augmentation)
        self.assertTrue(cp.augmentation.enabled)

        # Toggle multiscale HOG
        cp.use_multiscale_hog = True
        self.assertTrue(cp.use_multiscale_hog)
        self.assertTrue(cp.features.use_multiscale_hog)

    def test_two_way_user_config_symmetry(self) -> None:
        """UserConfig and ControlPanel must maintain two-way symmetry."""
        uc = UserConfig(enable_augmentation=True, use_multiscale_hog=True)
        cp = ControlPanel.from_user_config(uc)
        self.assertTrue(cp.enable_augmentation)
        self.assertTrue(cp.use_multiscale_hog)

        reconstructed_uc = cp.to_user_config()
        self.assertTrue(reconstructed_uc.enable_augmentation)
        self.assertTrue(reconstructed_uc.use_multiscale_hog)

    def test_signature_changes_when_augmentation_enabled(self) -> None:
        """Pipeline signature must change when augmentation is enabled to partition cache."""
        cp_clean = ControlPanel()
        sig_clean = cp_clean.get_pipeline_signature()

        cp_aug = ControlPanel()
        cp_aug.enable_augmentation = True
        sig_aug = cp_aug.get_pipeline_signature()

        self.assertNotEqual(sig_clean, sig_aug)

    def test_json_dict_roundtrip(self) -> None:
        """Serializing to dict and reconstructing must preserve augmentation settings."""
        cp = ControlPanel()
        cp.enable_augmentation = True
        cp.augmentation.copies_per_image = 2

        d = cp.to_dict()
        cp_reconstructed = ControlPanel.from_dict(d)
        self.assertTrue(cp_reconstructed.enable_augmentation)
        self.assertEqual(cp_reconstructed.augmentation.copies_per_image, 2)


class TestFineScaleHOGExtractor(unittest.TestCase):
    """Tests FineScaleHOGExtractor dimensions and feature extraction."""

    def setUp(self) -> None:
        self.img = np.zeros((48, 48, 3), dtype=np.uint8)
        self.img[15:35, 15:35] = [200, 200, 200]

    def test_fine_scale_hog_dimension(self) -> None:
        """FineScaleHOGExtractor on 32x32 center with 4x4 cells must yield exactly 1,764 dims."""
        ext = FineScaleHOGExtractor(canvas_size=(48, 48), center_crop_size=(32, 32), cell_size=(4, 4))
        self.assertEqual(ext.feature_dim, 1764)

        feat = ext.extract(self.img)
        self.assertEqual(feat.shape, (1764,))
        self.assertTrue(np.isfinite(feat).all())

    def test_multiscale_hog_integration(self) -> None:
        """CombinedFeatureExtractor total dimension must increase by 1,764 when multiscale is enabled."""
        cp_standard = ControlPanel()
        ext_standard = CombinedFeatureExtractor(cp_standard)
        base_dim = ext_standard.feature_dim

        cp_multi = ControlPanel()
        cp_multi.use_multiscale_hog = True
        ext_multi = CombinedFeatureExtractor(cp_multi)
        multi_dim = ext_multi.feature_dim

        self.assertEqual(multi_dim, base_dim + 1764)


if __name__ == "__main__":
    unittest.main()
