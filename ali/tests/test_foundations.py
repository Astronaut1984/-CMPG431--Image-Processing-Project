"""
================================================================================
UNIT TESTS: ali.tests.test_foundations
================================================================================

Automated regression suite verifying foundational primitives:
- safe_read_image (defensive reading)
- CanonicalConfig (geometry specification & serialization)
- canonical_normalize & NormalizationMeta (dual-interface & non-negative clamping)
- CanonicalNormalizer (stateful callable wrapper)
- RouteTag & DiagnosticReport (strongly-typed schema, validation & from_dict)
- BaseFeatureExtractor (invariant dimensionality, NaN check & extract_batch)
================================================================================
"""

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import cv2
import numpy as np

from ali.src.foundations import (
    BaseFeatureExtractor,
    CanonicalConfig,
    CanonicalNormalizer,
    DiagnosticReport,
    NormalizationMeta,
    RouteTag,
    canonical_normalize,
    safe_read_image,
)


def test_safe_read_image():
    # Valid image from GTSRB dataset
    valid_path = "data_set/0/00000_00000_00000.png"
    img = safe_read_image(valid_path)
    assert img is not None, "Failed to read existing image"
    assert isinstance(img, np.ndarray)
    assert img.dtype == np.uint8
    assert img.ndim == 3 and img.shape[2] == 3

    # Non-existent file
    assert safe_read_image("non_existent_file.png") is None

    # Directory path
    assert safe_read_image("data_set/0") is None


def test_canonical_config_serialization():
    # Valid config
    cfg = CanonicalConfig(target_size=(48, 48), pad_mode="reflect")
    assert cfg.target_size == (48, 48)

    # Test serialization to and from dict
    d = cfg.to_dict()
    assert d["target_size"] == [48, 48]
    assert d["pad_mode"] == "reflect"
    cfg_restored = CanonicalConfig.from_dict(d)
    assert cfg_restored.target_size == (48, 48)
    assert cfg_restored.pad_mode == "reflect"

    # Test list conversion
    cfg_from_list = CanonicalConfig(target_size=[64, 64])
    assert cfg_from_list.target_size == (64, 64)

    # Invalid size
    try:
        CanonicalConfig(target_size=(0, 48))
        assert False, "Should raise ValueError for non-positive size"
    except ValueError:
        pass

    # Invalid pad mode
    try:
        CanonicalConfig(pad_mode="invalid_mode")
        assert False, "Should raise ValueError for invalid pad_mode"
    except ValueError:
        pass


def test_canonical_normalize_square():
    img_48 = np.full((48, 48, 3), 128, dtype=np.uint8)
    norm, meta = canonical_normalize(img_48, target_size=(48, 48), return_meta=True)
    assert norm.shape == (48, 48, 3)
    assert np.array_equal(norm, img_48)
    assert meta.scale == 1.0
    assert meta.pad_top == 0 and meta.pad_left == 0


def test_canonical_normalize_with_config_object():
    cfg = CanonicalConfig(target_size=(32, 32), pad_mode="constant")
    img = np.ones((50, 50, 3), dtype=np.uint8) * 100
    norm = canonical_normalize(img, config=cfg)
    assert norm.shape == (32, 32, 3)


def test_canonical_normalize_tall_with_meta():
    tall = np.full((100, 25, 3), 50, dtype=np.uint8)
    norm, meta = canonical_normalize(tall, target_size=(48, 48), pad_mode="constant", return_meta=True)
    assert norm.shape == (48, 48, 3)
    # Expected width: round(25 * (48/100)) = 12
    # pad_left = (48 - 12) // 2 = 18. Margins must be 0 for constant pad.
    assert np.all(norm[:, :18] == 0)
    assert np.all(norm[:, 30:] == 0)
    assert meta.scaled_h == 48
    assert meta.scaled_w == 12
    assert meta.pad_left == 18
    assert meta.pad_right == 18
    assert meta.pad_top == 0
    assert meta.pad_bottom == 0


def test_canonical_normalize_wide():
    wide = np.full((25, 100, 3), 50, dtype=np.uint8)
    norm = canonical_normalize(wide, target_size=(48, 48), pad_mode="constant")
    assert norm.shape == (48, 48, 3)
    assert np.all(norm[:18, :] == 0)
    assert np.all(norm[30:, :] == 0)


def test_canonical_normalize_channel_adaptability():
    # 2D Grayscale image
    gray = np.full((64, 32), 200, dtype=np.uint8)
    norm_gray = canonical_normalize(gray, target_size=(48, 48), pad_mode="constant")
    assert norm_gray.shape == (48, 48)
    assert norm_gray.ndim == 2

    # 4-channel BGRA image
    bgra = np.full((64, 32, 4), 100, dtype=np.uint8)
    norm_bgra = canonical_normalize(bgra, target_size=(48, 48), pad_mode="constant")
    assert norm_bgra.shape == (48, 48, 4)


def test_canonical_normalizer_custom_config():
    # Test configuring custom 64x64 geometry via CanonicalConfig
    custom_cfg = CanonicalConfig(target_size=(64, 64), pad_mode="reflect")
    normalizer = CanonicalNormalizer(config=custom_cfg)
    img = np.zeros((30, 40, 3), dtype=np.uint8)
    out = normalizer(img)
    assert out.shape == (64, 64, 3)


def test_route_tag_and_diagnostic_report_roundtrip():
    # RouteTag enum testing
    assert RouteTag.DEEP_SHADOW.value == "DEEP_SHADOW"

    # Report instantiation with raw string auto-conversion
    rep = DiagnosticReport(
        is_dark=True,
        dark_ratio=0.35,
        mean_v=42.5,
        is_noisy=True,
        noise_sigma=14.2,
        has_specular_glare=False,
        glare_ratio=0.01,
        has_compound_clutter=True,
        clutter_valley_y=32,
        route_tag="DEEP_SHADOW",  # string auto-converted to RouteTag
    )
    assert rep.route_tag == RouteTag.DEEP_SHADOW
    d = rep.to_dict()
    assert d["is_dark"] is True
    assert d["route_tag"] == "DEEP_SHADOW"

    # Test from_dict roundtrip
    restored = DiagnosticReport.from_dict(d)
    assert restored.is_dark == rep.is_dark
    assert restored.dark_ratio == rep.dark_ratio
    assert restored.mean_v == rep.mean_v
    assert restored.route_tag == RouteTag.DEEP_SHADOW
    assert restored.clutter_valley_y == 32

    summary = rep.summary_str()
    assert "DEEP_SHADOW" in summary
    assert "DARK" in summary

    # Validation: invalid route tag
    try:
        DiagnosticReport(route_tag="NON_EXISTENT_ROUTE")
        assert False, "Should raise ValueError for invalid route tag"
    except ValueError:
        pass

    # Validation: dark_ratio out of bounds
    try:
        DiagnosticReport(dark_ratio=1.5)
        assert False, "Should raise ValueError for dark_ratio > 1.0"
    except ValueError:
        pass


def test_base_feature_extractor_contract_and_batch():
    class DummyExtractor(BaseFeatureExtractor):
        @property
        def feature_dim(self) -> int:
            return 8

        @property
        def feature_name(self) -> str:
            return "dummy_test"

        def _compute(self, image: np.ndarray) -> np.ndarray:
            return np.ones(8, dtype=np.float32) * float(image.mean())

    ext = DummyExtractor()
    sample_img1 = np.ones((48, 48, 3), dtype=np.uint8) * 10
    sample_img2 = np.ones((48, 48, 3), dtype=np.uint8) * 20

    # Test single extraction
    f = ext(sample_img1)
    assert f.shape == (8,)
    assert f.dtype == np.float32
    assert np.all(f == 10.0)

    # Test extract_batch
    batch = [sample_img1, sample_img2]
    X = ext.extract_batch(batch)
    assert X.shape == (2, 8)
    assert X.dtype == np.float32
    assert np.all(X[0] == 10.0)
    assert np.all(X[1] == 20.0)

    # Test empty batch
    empty_X = ext.extract_batch([])
    assert empty_X.shape == (0, 8)
    assert empty_X.dtype == np.float32


def test_base_feature_extractor_dimension_check():
    class BadDimExtractor(BaseFeatureExtractor):
        @property
        def feature_dim(self) -> int:
            return 8

        @property
        def feature_name(self) -> str:
            return "bad_dim"

        def _compute(self, image: np.ndarray) -> np.ndarray:
            return np.ones(12, dtype=np.float32)

    ext = BadDimExtractor()
    sample_img = np.zeros((48, 48, 3), dtype=np.uint8)
    try:
        ext(sample_img)
        assert False, "Should have raised ValueError"
    except ValueError as e:
        assert "mismatch" in str(e)


def test_base_feature_extractor_nan_check():
    class NaNExtractor(BaseFeatureExtractor):
        @property
        def feature_dim(self) -> int:
            return 8

        @property
        def feature_name(self) -> str:
            return "nan_test"

        def _compute(self, image: np.ndarray) -> np.ndarray:
            arr = np.ones(8, dtype=np.float32)
            arr[2] = np.nan
            return arr

    ext = NaNExtractor()
    sample_img = np.zeros((48, 48, 3), dtype=np.uint8)
    try:
        ext(sample_img)
        assert False, "Should have raised ValueError"
    except ValueError as e:
        assert "NaN or Inf" in str(e)


if __name__ == "__main__":
    test_safe_read_image()
    test_canonical_config_serialization()
    test_canonical_normalize_square()
    test_canonical_normalize_with_config_object()
    test_canonical_normalize_tall_with_meta()
    test_canonical_normalize_wide()
    test_canonical_normalize_channel_adaptability()
    test_canonical_normalizer_custom_config()
    test_route_tag_and_diagnostic_report_roundtrip()
    test_base_feature_extractor_contract_and_batch()
    test_base_feature_extractor_dimension_check()
    test_base_feature_extractor_nan_check()
    print("All unit tests passed successfully!")
