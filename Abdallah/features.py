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


def decode_image(buf):
    """PNG bytes -> 8-bit BGR, or None if unreadable. Used by BOTH training and predict.py,
    so gray / alpha / 16-bit / EXIF-rotated files are handled identically."""
    img = cv2.imdecode(np.frombuffer(buf, np.uint8), cv2.IMREAD_COLOR)
    return None if img is None or img.size == 0 else img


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


# ----------------------------------------------------------------------------- variants under test
_HOG64 = cv2.HOGDescriptor((64, 64), (16, 16), (8, 8), (8, 8), 9)          # 1764 values
_HOG_SYMBOL = cv2.HOGDescriptor((40, 40), (8, 8), (4, 4), (4, 4), 9)        # 2916 values


def stage1_features_64(img, crop=CROP):
    """Same as stage1_features but on a 64x64 sign (finer detail) -> 3528 floats."""
    sign = cv2.resize(crop_border(to_bgr(img), crop), (64, 64), interpolation=cv2.INTER_AREA)
    gray = cv2.equalizeHist(cv2.cvtColor(sign, cv2.COLOR_BGR2GRAY))
    return np.concatenate([_HOG64.compute(gray).ravel(),
                           _HOG64.compute(redness(sign)).ravel()]).astype(np.float32)


def symbol_features(img, crop=CROP):
    """Inner symbol of red-ring signs (digits or truck/car): central 60% of a 64x64
    sign -> fine HOG (4 px cells) + 24x24 contrast-stretched thumbnail -> 3492 floats."""
    S = DIGIT_SIZE
    sign = cv2.resize(crop_border(to_bgr(img), crop), (S, S), interpolation=cv2.INTER_CUBIC)
    gray = cv2.cvtColor(sign, cv2.COLOR_BGR2GRAY)
    c = gray[int(.2 * S):int(.8 * S), int(.2 * S):int(.8 * S)].astype(np.float32)
    c = cv2.normalize(c, None, 0, 1, cv2.NORM_MINMAX)
    hog = _HOG_SYMBOL.compute((cv2.resize(c, (40, 40)) * 255).astype(np.uint8)).ravel()
    thumb = cv2.resize(c, (24, 24), interpolation=cv2.INTER_AREA).ravel()
    return np.concatenate([hog, thumb]).astype(np.float32)


def digit_symbol_features(img, crop=CROP):
    return np.concatenate([stage2_features(img, crop), symbol_features(img, crop)])


FEATURE_SETS = {
    "s1": stage1_features,
    "s1_64": stage1_features_64,
    "digit": stage2_features,
    "symbol": symbol_features,
    "digit+symbol": digit_symbol_features,
}


_HOG_DIGIT8 = cv2.HOGDescriptor((32, 40), (16, 16), (8, 8), (8, 8), 9)        # 432 values


def stage2_features_v2(img, crop=CROP):
    """Sweep winner for Speed 20 vs 30 (pair errors 47 -> 32 in screening):
    equalised digit band, coarser HOG (8 px cells) of the left digit, the band
    thumbnail, plus the symbol features of the sign centre."""
    S = DIGIT_SIZE
    sign = cv2.resize(crop_border(to_bgr(img), crop), (S, S), interpolation=cv2.INTER_CUBIC)
    gray = cv2.cvtColor(sign, cv2.COLOR_BGR2GRAY)
    band = cv2.equalizeHist(gray[int(.2 * S):int(.8 * S), int(.08 * S):int(.92 * S)])
    band = cv2.normalize(band.astype(np.float32), None, 0, 1, cv2.NORM_MINMAX)
    left = band[:, :band.shape[1] // 2 + 2]
    hog = _HOG_DIGIT8.compute((cv2.resize(left, (32, 40)) * 255).astype(np.uint8)).ravel()
    thumb = cv2.resize(band, (24, 14), interpolation=cv2.INTER_AREA).ravel()
    return np.concatenate([hog, thumb, symbol_features(img, crop)]).astype(np.float32)


FEATURE_SETS["digit_v2"] = stage2_features_v2


# ----------------------------------------------------------------------------- texture (LBP)
def _make_lbp_lut():
    """Map each 8-bit LBP code to one of 58 'uniform' patterns (<= 2 bit flips) or bin 58."""
    lut = np.full(256, 58, np.uint8)
    k = 0
    for v in range(256):
        bits = [(v >> i) & 1 for i in range(8)]
        if sum(bits[i] != bits[(i + 1) % 8] for i in range(8)) <= 2:
            lut[v] = k
            k += 1
    return lut


_LBP_LUT = _make_lbp_lut()


def lbp_hist(gray, radius=2, grid=4, sqrt=False):
    """Uniform LBP: compare each pixel with 8 neighbours `radius` px away (1 = brighter or equal),
    histogram the 59 pattern types in each cell of a grid x grid layout -> 59*grid^2 values."""
    r = radius
    g = gray.astype(np.int16)
    c = g[r:-r, r:-r]
    H, W = g.shape
    offs = [(-r, -r), (-r, 0), (-r, r), (0, r), (r, r), (r, 0), (r, -r), (0, -r)]
    code = np.zeros_like(c, dtype=np.uint8)
    for i, (dy, dx) in enumerate(offs):
        code |= ((g[r + dy:H - r + dy, r + dx:W - r + dx] >= c).astype(np.uint8) << i)
    u = _LBP_LUT[code]
    h, w = u.shape
    out = []
    for gy in range(grid):
        for gx in range(grid):
            cell = u[gy * h // grid:(gy + 1) * h // grid, gx * w // grid:(gx + 1) * w // grid]
            hist = np.bincount(cell.ravel(), minlength=59).astype(np.float32)
            out.append(hist / max(hist.sum(), 1))
    e = np.concatenate(out)
    if sqrt:                                  # Hellinger-style: tames dominant patterns
        e = np.sqrt(e)
    return e / (np.linalg.norm(e) + 1e-6) * np.sqrt(len(e))      # same block scaling as the sweep


_HOG48_SIGNED = cv2.HOGDescriptor((SIZE, SIZE), (16, 16), (8, 8), (8, 8), 18, 1, -1.0, 0, 0.2, False, 64, True)


def stage1_features_lbp(img, crop=CROP, signed=False, red_signed=None, lbp_sqrt=False):
    """Stage-1 features + LBP texture (radius 2, 4x4 grid) of the equalised gray sign.
    signed=True uses 18-bin signed-gradient HOG (dark-on-light vs light-on-dark edges differ);
    red_signed overrides it for the redness channel only; lbp_sqrt square-roots the histograms."""
    sign = cv2.resize(crop_border(to_bgr(img), crop), (SIZE, SIZE), interpolation=cv2.INTER_AREA)
    gray = cv2.equalizeHist(cv2.cvtColor(sign, cv2.COLOR_BGR2GRAY))
    hg = _HOG48_SIGNED if signed else _HOG48
    hr = hg if red_signed is None else (_HOG48_SIGNED if red_signed else _HOG48)
    return np.concatenate([hg.compute(gray).ravel(), hr.compute(redness(sign)).ravel(),
                           lbp_hist(gray, sqrt=lbp_sqrt)]).astype(np.float32)


def stage1_features_signed_lbp(img, crop=CROP):
    return stage1_features_lbp(img, crop, signed=True)


FEATURE_SETS["s1_lbp"] = stage1_features_lbp
FEATURE_SETS["s1_signed_lbp"] = stage1_features_signed_lbp
FEATURE_SETS["s1_signed_lbpsqrt"] = lambda img, crop=CROP: stage1_features_lbp(img, crop, signed=True, lbp_sqrt=True)
FEATURE_SETS["s1_redsigned_lbp"] = lambda img, crop=CROP: stage1_features_lbp(img, crop, red_signed=True)
