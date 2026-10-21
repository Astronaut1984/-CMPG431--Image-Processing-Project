"""
features.py — preprocessing + feature extraction, shared by training and predict.py.

Pipeline for one image (BGR uint8, any size):
    1. crop a fixed border (GTSRB images keep ~10% background around the sign)
    2. resize to a fixed square
    3. stage-1 features : HOG on histogram-equalised gray + HOG on a "redness" map
    4. stage-2 features : high-resolution HOG of the left digit (Speed 20 vs Speed 30)

Everything here is deterministic (no randomness) so predictions are repeatable.
"""

import cv2
import numpy as np

# ----------------------------------------------------------------------------- config
CROP = 0.15          # fraction removed from EACH edge before resizing
SIZE = 48            # stage-1 working size (pixels)
DIGIT_SIZE = 64      # stage-2 working size (pixels)

# HOG(window, block, block stride, cell, bins)
_HOG48 = cv2.HOGDescriptor((SIZE, SIZE), (16, 16), (8, 8), (8, 8), 9)        # 900 values
_HOG_DIGIT = cv2.HOGDescriptor((32, 40), (8, 8), (4, 4), (4, 4), 9)          # 2268 values


# ----------------------------------------------------------------------------- helpers
def crop_border(img, frac=CROP):
    """Remove `frac` of the height/width from every edge."""
    h, w = img.shape[:2]
    dy, dx = int(round(frac * h)), int(round(frac * w))
    return img[dy:h - dy, dx:w - dx]


def to_bgr(img):
    """Accept gray / BGR / BGRA input and always return 3-channel BGR."""
    if img.ndim == 2:
        return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    if img.shape[2] == 4:
        return cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
    return img


def redness(bgr):
    """Chromatic red map in [0,255]: (R - max(G,B)) / (R+G+B), boosted x3.

    Dividing by the brightness makes it insensitive to illumination, so the red
    ring of speed / truck signs lights up whether the photo is dark or bright.
    """
    f = bgr.astype(np.float32)
    b, g, r = f[..., 0], f[..., 1], f[..., 2]
    v = (r - np.maximum(g, b)) / (b + g + r + 1.0) * 3.0
    return (np.clip(v, 0.0, 1.0) * 255).astype(np.uint8)


# ----------------------------------------------------------------------------- stage 1
def stage1_features(img, crop=CROP):
    """HOG(equalised gray) ++ HOG(redness) on the cropped 48x48 sign -> 1800 floats."""
    sign = cv2.resize(crop_border(to_bgr(img), crop), (SIZE, SIZE), interpolation=cv2.INTER_AREA)
    gray = cv2.equalizeHist(cv2.cvtColor(sign, cv2.COLOR_BGR2GRAY))
    return np.concatenate([_HOG48.compute(gray).ravel(),
                           _HOG48.compute(redness(sign)).ravel()]).astype(np.float32)


# ----------------------------------------------------------------------------- stage 2
def stage2_features(img, crop=CROP):
    """Features that look only at the digits (for Speed 20 vs Speed 30).

    The two signs differ only in the LEFT digit (2 vs 3), so we zoom on it:
      - fine HOG (4 px cells) of the left half of the digit band
      - a tiny 24x14 min-max normalised thumbnail of the whole digit band
    """
    S = DIGIT_SIZE
    sign = cv2.resize(crop_border(to_bgr(img), crop), (S, S), interpolation=cv2.INTER_CUBIC)
    gray = cv2.cvtColor(sign, cv2.COLOR_BGR2GRAY)
    band = gray[int(.2 * S):int(.8 * S), int(.08 * S):int(.92 * S)].astype(np.float32)
    band = cv2.normalize(band, None, 0, 1, cv2.NORM_MINMAX)
    left = band[:, :band.shape[1] // 2 + 2]
    left_u8 = (cv2.resize(left, (32, 40)) * 255).astype(np.uint8)
    hog = _HOG_DIGIT.compute(left_u8).ravel()
    thumb = cv2.resize(band, (24, 14), interpolation=cv2.INTER_AREA).ravel()
    return np.concatenate([hog, thumb]).astype(np.float32)
