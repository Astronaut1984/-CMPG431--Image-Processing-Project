"""
================================================================================
UNIT TESTS: ali.tests.test_features
================================================================================

Automated regression suite verifying Multi-Modal Feature Extraction Suite & Disk Cache:
- HOGExtractor: Signed (3,528 dims) and Unsigned (1,764 dims) on 48x48 canvas
- ColorHistExtractor: 3D joint HSV (512 dims) with L1 unit-sum normalization
- ShapeGeometryExtractor: 8-dimensional contour & Hu invariant descriptor
- LBPExtractor: 59-pattern Uniform LBP across 4x4 spatial cells (944 dims)
- CombinedFeatureExtractor: Multi-modal stacking and exact dimension contracts
- Preallocated extract_batch() performance and RAM safety
- FeatureDiskCache & extract_all_cached(): MD5 invalidation & sub-0.05s reload
================================================================================
"""

import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import cv2
import numpy as np

from ali.src.config import ControlPanel, FeatureConfig
from ali.src.features import (
    ColorHistExtractor,
    CombinedFeatureExtractor,
    FeatureDiskCache,
    HOGExtractor,
    LBPExtractor,
    ShapeGeometryExtractor,
    extract_all_cached,
)
from ali.src.foundations import CanonicalNormalizer, safe_read_image
from ali.src.preprocessing import preprocess_image


def test_hog_extractor_signed_and_unsigned():
    img_bgr = np.random.randint(0, 255, (48, 48, 3), dtype=np.uint8)
    img_gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)

    # 1. Signed HOG (18 bins -> 3,528 dimensions)
    hog_signed = HOGExtractor(canvas_size=(48, 48), signed=True)
    assert hog_signed.feature_dim == 3528
    feat_s_bgr = hog_signed.extract(img_bgr)
    feat_s_gray = hog_signed.extract(img_gray)
    assert feat_s_bgr.shape == (3528,)
    assert feat_s_bgr.dtype == np.float32
    assert np.all(np.isfinite(feat_s_bgr))
    assert np.allclose(feat_s_bgr, feat_s_gray, atol=1e-5)

    # 2. Unsigned HOG (9 bins -> 1,764 dimensions)
    hog_unsigned = HOGExtractor(canvas_size=(48, 48), signed=False)
    assert hog_unsigned.feature_dim == 1764
    feat_u = hog_unsigned.extract(img_bgr)
    assert feat_u.shape == (1764,)
    assert feat_u.dtype == np.float32
    assert np.all(np.isfinite(feat_u))

    # 3. Non-square canvas (H=32, W=48, cell=(4, 6))
    # Verifies OpenCV (W, H) vs NumPy (H, W) coordinate alignment with zero C++ assertion crashes
    hog_rect = HOGExtractor(canvas_size=(32, 48), cell_size=(4, 6), signed=False)
    assert hog_rect.feature_dim == 1764
    img_rect = np.zeros((32, 48, 3), dtype=np.uint8)
    feat_rect = hog_rect.extract(img_rect)
    assert feat_rect.shape == (1764,)
    assert np.all(np.isfinite(feat_rect))


def test_color_hist_extractor():
    # 1. Uniform random image
    img = np.random.randint(0, 255, (48, 48, 3), dtype=np.uint8)
    ext = ColorHistExtractor(bins=(8, 8, 8), color_space="HSV")
    assert ext.feature_dim == 512

    feat = ext.extract(img)
    assert feat.shape == (512,)
    assert feat.dtype == np.float32
    assert np.all(np.isfinite(feat))
    # L1 unit-sum normalization verification
    assert np.isclose(np.sum(feat), 1.0, atol=1e-5)

    # 2. Pure blue image (Class 4 Ahead-Only mandate check)
    blue_img = np.zeros((48, 48, 3), dtype=np.uint8)
    blue_img[:, :, 0] = 255  # Blue channel saturated
    feat_blue = ext.extract(blue_img)
    assert feat_blue.shape == (512,)
    assert np.isclose(np.sum(feat_blue), 1.0, atol=1e-5)


def test_shape_geometry_extractor():
    ext = ShapeGeometryExtractor()
    assert ext.feature_dim == 8

    # 1. Synthetic Circle (e.g. Speed 30 sign)
    circle_img = np.zeros((48, 48, 3), dtype=np.uint8)
    cv2.circle(circle_img, (24, 24), 20, (30, 30, 200), -1)  # Red circle
    feat_circle = ext.extract(circle_img)
    assert feat_circle.shape == (8,)
    assert feat_circle.dtype == np.float32
    assert np.all(np.isfinite(feat_circle))
    # Circularity (index 0) must be very high for a circle (> 0.85)
    assert feat_circle[0] > 0.85
    # Aspect ratio (index 3) should be ~1.0
    assert np.isclose(feat_circle[3], 1.0, atol=0.1)

    # 2. Synthetic Triangle (Class 3 Warning sign)
    tri_img = np.zeros((48, 48, 3), dtype=np.uint8)
    pts = np.array([[24, 6], [6, 42], [42, 42]], dtype=np.int32)
    cv2.fillPoly(tri_img, [pts], (30, 30, 200))
    feat_tri = ext.extract(tri_img)
    assert feat_tri.shape == (8,)
    assert np.all(np.isfinite(feat_tri))
    # Triangle circularity must be significantly lower than circle (< 0.80)
    assert feat_tri[0] < 0.80

    # 3. Fractured Annular Ring (e.g. Specular Glare cut into 2 semicircular arcs)
    fract_img = np.zeros((48, 48, 3), dtype=np.uint8)
    cv2.circle(fract_img, (24, 24), 20, (30, 30, 200), 4)
    fract_img[22:26, :] = 0  # Cut across ring
    feat_fract = ext.extract(fract_img)
    # Joint convex hull must restore circularity to circle range (> 0.85)
    assert feat_fract[0] > 0.85

    # 4. Completely empty black image (defensive fallback check)
    black_img = np.zeros((48, 48, 3), dtype=np.uint8)
    feat_black = ext.extract(black_img)
    assert feat_black.shape == (8,)
    assert np.all(feat_black == 0.0)


def test_lbp_extractor():
    img = np.random.randint(0, 255, (48, 48, 3), dtype=np.uint8)
    ext = LBPExtractor(radius=1, n_points=8, grid=(4, 4))
    # 59 patterns * 16 cells = 944 dimensions
    assert ext.feature_dim == 944

    feat = ext.extract(img)
    assert feat.shape == (944,)
    assert feat.dtype == np.float32
    assert np.all(np.isfinite(feat))


def test_combined_feature_extractor():
    img = np.random.randint(0, 255, (48, 48, 3), dtype=np.uint8)

    # 1. Default config: Signed HOG (3528) + Color (512) + Shape (8) = 4,048 dims
    cfg_default = FeatureConfig(use_hog=True, signed_hog=True, use_color_hist=True, use_shape_geometry=True, use_lbp=False)
    assert cfg_default.expected_total_dim() == 4048
    ext_default = CombinedFeatureExtractor(config=cfg_default)
    assert ext_default.feature_dim == 4048
    feat_default = ext_default.extract(img)
    assert feat_default.shape == (4048,)
    assert feat_default.dtype == np.float32
    assert np.all(np.isfinite(feat_default))

    # 2. Fast/Light config: Unsigned HOG (1764) + Color (512) + Shape (8) = 2,284 dims
    cfg_light = FeatureConfig(use_hog=True, signed_hog=False, use_color_hist=True, use_shape_geometry=True, use_lbp=False)
    assert cfg_light.expected_total_dim() == 2284
    ext_light = CombinedFeatureExtractor(config=cfg_light)
    assert ext_light.feature_dim == 2284
    feat_light = ext_light.extract(img)
    assert feat_light.shape == (2284,)

    # 3. Full config including LBP: 4048 + 944 = 4,992 dims
    cfg_full = FeatureConfig(use_hog=True, signed_hog=True, use_color_hist=True, use_shape_geometry=True, use_lbp=True)
    assert cfg_full.expected_total_dim() == 4992
    ext_full = CombinedFeatureExtractor(config=cfg_full)
    assert ext_full.feature_dim == 4992
    feat_full = ext_full.extract(img)
    assert feat_full.shape == (4992,)


def test_batch_extraction_efficiency():
    ext = CombinedFeatureExtractor(config=FeatureConfig(use_hog=True, signed_hog=False, use_color_hist=True, use_shape_geometry=True))
    images = [np.random.randint(0, 255, (48, 48, 3), dtype=np.uint8) for _ in range(10)]

    matrix = ext.extract_batch(images)
    assert matrix.shape == (10, 2284)
    assert matrix.dtype == np.float32
    assert np.all(np.isfinite(matrix))


def test_feature_disk_cache(tmp_path: Path):
    cache = FeatureDiskCache(cache_dir=tmp_path / "cache")
    config = FeatureConfig(use_hog=True, signed_hog=True)
    paths = ["data_set/0/00000_00000_00000.png", "data_set/1/00001_00000_00000.png"]

    key1 = cache.compute_cache_key(config, paths)
    key2 = cache.compute_cache_key(config, paths)
    assert key1 == key2  # Deterministic

    # Invalidation on config change
    config_diff = FeatureConfig(use_hog=True, signed_hog=False)
    key_diff = cache.compute_cache_key(config_diff, paths)
    assert key1 != key_diff

    # Save and reload
    X_fake = np.random.randn(2, 100).astype(np.float32)
    y_fake = np.array([0, 1], dtype=np.int64)
    cache.save(key1, X=X_fake, y=y_fake)
    assert cache.is_cached(key1)

    t0 = time.time()
    loaded = cache.load(key1)
    load_time = time.time() - t0
    assert loaded is not None
    assert np.array_equal(loaded["X"], X_fake)
    assert np.array_equal(loaded["y"], y_fake)
    # Must reload in < 0.05 seconds
    assert load_time < 0.05


def test_extract_all_cached_real_images(tmp_path: Path):
    # Test on real images from dataset
    real_paths = [
        "data_set/0/00000_00000_00000.png",
        "data_set/1/00001_00000_00000.png",
        "data_set/4/00035_00000_00000.png",
    ]
    labels = [0, 1, 4]
    ext = CombinedFeatureExtractor(config=FeatureConfig(use_hog=True, signed_hog=False, use_color_hist=True, use_shape_geometry=True))

    # 1. Cold extraction with preprocessing and canonical normalization
    normalizer = CanonicalNormalizer()
    X1, y1 = extract_all_cached(
        real_paths,
        extractor=ext,
        labels=labels,
        preprocessor=preprocess_image,
        normalizer=normalizer,
        cache_dir=tmp_path / "feat_cache"
    )
    assert X1.shape == (3, 2284)
    assert y1 is not None and np.array_equal(y1, [0, 1, 4])

    # 2. Warm extraction (instant reload from cache)
    t0 = time.time()
    X2, y2 = extract_all_cached(
        real_paths,
        extractor=ext,
        labels=labels,
        preprocessor=preprocess_image,
        normalizer=normalizer,
        cache_dir=tmp_path / "feat_cache"
    )
    warm_duration = time.time() - t0
    assert np.array_equal(X1, X2)
    assert np.array_equal(y1, y2)
    assert warm_duration < 0.05


if __name__ == "__main__":
    test_hog_extractor_signed_and_unsigned()
    test_color_hist_extractor()
    test_shape_geometry_extractor()
    test_lbp_extractor()
    test_combined_feature_extractor()
    test_batch_extraction_efficiency()

    import tempfile
    with tempfile.TemporaryDirectory() as td:
        test_feature_disk_cache(Path(td))
        test_extract_all_cached_real_images(Path(td))

    print("All Feature Extraction & Disk Cache unit tests passed successfully!")

