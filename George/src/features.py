"""Preprocessing + feature extraction.

SHARED by train.py and predict.py. Everything here must be a pure per-image
function: no fitting, no dataset statistics. Anything that learns from data
(scaler, PCA, ...) belongs in model.py so it stays inside the CV folds.
"""

import hashlib

import cv2
import numpy as np

from .config import CACHE_DIR, IMG_SIZE

# Bump when preprocess/extract_features change, so stale caches are ignored.
FEATURE_VERSION = "v0.1"


def preprocess(img_bgr: np.ndarray) -> np.ndarray:
    """Defect handling: resize, lighting/glare correction, denoise, ..."""
    img = cv2.resize(img_bgr, IMG_SIZE)
    # TODO: CLAHE on L channel, denoising, glare handling, ...
    return img


def extract_features(img_bgr: np.ndarray) -> np.ndarray:
    """One image -> 1-D float feature vector."""
    img = preprocess(img_bgr)
    parts = []
    # TODO: HSV color histograms, HOG on grayscale, shape/contour descriptors, ...
    # parts.append(color_hist(img)); parts.append(hog(img)); ...

    # Baseline: HSV Color histogram + HOG on grayscale

    # Calculate HSV Histogram
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    hsv_hist = cv2.calcHist([hsv], [0, 1, 2], None, [8, 8, 8], [0, 180, 0, 256, 0, 256])

    # Calculate HOG Descriptor
    hog = cv2.HOGDescriptor(IMG_SIZE, (16, 16), (8, 8), (8, 8), 9)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    hog_desc = hog.compute(gray).flatten()

    # Append features to parts list
    parts.append(hsv_hist.flatten())
    parts.append(hog_desc)

    if not parts:
        raise NotImplementedError("implement extract_features")
    return np.concatenate(parts).astype(np.float32)


def extract_all(paths, use_cache: bool = True) -> np.ndarray:
    """Features for a list of image paths, cached on disk (training only)."""
    key = hashlib.md5((FEATURE_VERSION + "".join(paths)).encode()).hexdigest()[:10]
    cache_file = CACHE_DIR / f"features_{key}.npy"
    if use_cache and cache_file.exists():
        return np.load(cache_file)

    feats = []
    for p in paths:
        img = cv2.imread(p, cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError(f"unreadable image: {p}")
        feats.append(extract_features(img))
    X = np.vstack(feats)

    if use_cache:
        CACHE_DIR.mkdir(exist_ok=True)
        np.save(cache_file, X)
    return X
