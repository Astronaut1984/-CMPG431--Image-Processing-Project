"""
variants.py — every feature set the experiments refer to by name (FEATURE_SETS).

The final ones are the pipeline's own functions:
    "s1_signed_lbp"  = pipeline.features.stage1_features
    "digit_v2"       = pipeline.features.digit_features
The rest are earlier variants, kept exactly as they were run so that every result in
research/results/ can be reproduced:
    "s1"             HOG (unsigned, 9 bins) of equalised gray + redness            1,800
    "s1_64"          the same at 64 x 64                                           3,528
    "s1_lbp"         "s1" + LBP texture                                            2,744
    "s1_signed_lbpsqrt", "s1_redsigned_lbp"   round-2 variations of the final
    "digit"          first digit specialist: fine HOG of the left digit + band     2,604
    "symbol"         fine HOG + thumbnail of the sign centre                       3,492
    "digit+symbol"   both
Round-3 sets are registered in research/experiments.py.
"""

import cv2
import numpy as np

from pipeline.config import CROP, DIGIT_SIZE, SIGN_SIZE
from pipeline.features import UNIFORM_LUT, digit_features, stage1_features
from pipeline.images import crop_border, redness, to_bgr

_HOG48 = cv2.HOGDescriptor((SIGN_SIZE, SIGN_SIZE), (16, 16), (8, 8), (8, 8), 9)          # 900
_HOG48_SIGNED = cv2.HOGDescriptor((SIGN_SIZE, SIGN_SIZE), (16, 16), (8, 8), (8, 8), 18, 1, -1.0, 0, 0.2,
                                  False, 64, True)                                        # 1,800
_HOG64 = cv2.HOGDescriptor((64, 64), (16, 16), (8, 8), (8, 8), 9)                          # 1,764
_HOG_DIGIT4 = cv2.HOGDescriptor((32, 40), (8, 8), (4, 4), (4, 4), 9)                       # 2,268
_HOG_SYMBOL = cv2.HOGDescriptor((40, 40), (8, 8), (4, 4), (4, 4), 9)                       # 2,916


def _gray_and_red(img, crop, size):
    sign = cv2.resize(crop_border(to_bgr(img), crop), (size, size), interpolation=cv2.INTER_AREA)
    return cv2.equalizeHist(cv2.cvtColor(sign, cv2.COLOR_BGR2GRAY)), redness(sign)


def s1(img, crop=CROP):
    gray, red = _gray_and_red(img, crop, SIGN_SIZE)
    return np.concatenate([_HOG48.compute(gray).ravel(), _HOG48.compute(red).ravel()]).astype(np.float32)


def s1_64(img, crop=CROP):
    gray, red = _gray_and_red(img, crop, 64)
    return np.concatenate([_HOG64.compute(gray).ravel(), _HOG64.compute(red).ravel()]).astype(np.float32)


def lbp_hist(gray, radius=2, grid=4, sqrt=False):
    """Uniform LBP histograms as in pipeline.features.lbp_histograms, plus an optional
    square root of the histograms before normalising (a round-2 variant)."""
    r = radius
    g = gray.astype(np.int16)
    c = g[r:-r, r:-r]
    H, W = g.shape
    offs = [(-r, -r), (-r, 0), (-r, r), (0, r), (r, r), (r, 0), (r, -r), (0, -r)]
    code = np.zeros_like(c, dtype=np.uint8)
    for i, (dy, dx) in enumerate(offs):
        code |= ((g[r + dy:H - r + dy, r + dx:W - r + dx] >= c).astype(np.uint8) << i)
    u = UNIFORM_LUT[code]
    h, w = u.shape
    out = []
    for gy in range(grid):
        for gx in range(grid):
            cell = u[gy * h // grid:(gy + 1) * h // grid, gx * w // grid:(gx + 1) * w // grid]
            hist = np.bincount(cell.ravel(), minlength=59).astype(np.float32)
            out.append(hist / max(hist.sum(), 1))
    e = np.concatenate(out)
    if sqrt:
        e = np.sqrt(e)
    return e / (np.linalg.norm(e) + 1e-6) * np.sqrt(len(e))


def s1_lbp(img, crop=CROP, signed=False, red_signed=None, lbp_sqrt=False):
    """HOG of gray + HOG of redness + LBP. signed: 18-bin signed HOG on both channels;
    red_signed overrides it for the redness channel only; lbp_sqrt: square-rooted LBP."""
    gray, red = _gray_and_red(img, crop, SIGN_SIZE)
    hg = _HOG48_SIGNED if signed else _HOG48
    hr = hg if red_signed is None else (_HOG48_SIGNED if red_signed else _HOG48)
    return np.concatenate([hg.compute(gray).ravel(), hr.compute(red).ravel(),
                           lbp_hist(gray, sqrt=lbp_sqrt)]).astype(np.float32)


def digit(img, crop=CROP):
    """First digit specialist: fine HOG (4 px cells) of the left half of the min-max
    stretched digit band + a 24 x 14 thumbnail of the band."""
    S = DIGIT_SIZE
    sign = cv2.resize(crop_border(to_bgr(img), crop), (S, S), interpolation=cv2.INTER_CUBIC)
    gray = cv2.cvtColor(sign, cv2.COLOR_BGR2GRAY)
    band = gray[int(.2 * S):int(.8 * S), int(.08 * S):int(.92 * S)].astype(np.float32)
    band = cv2.normalize(band, None, 0, 1, cv2.NORM_MINMAX)
    left = band[:, :band.shape[1] // 2 + 2]
    hog = _HOG_DIGIT4.compute((cv2.resize(left, (32, 40)) * 255).astype(np.uint8)).ravel()
    thumb = cv2.resize(band, (24, 14), interpolation=cv2.INTER_AREA).ravel()
    return np.concatenate([hog, thumb]).astype(np.float32)


def symbol(img, crop=CROP):
    """Centre 60% of the 64 x 64 sign: fine HOG + 24 x 24 thumbnail (also part of digit_v2)."""
    S = DIGIT_SIZE
    sign = cv2.resize(crop_border(to_bgr(img), crop), (S, S), interpolation=cv2.INTER_CUBIC)
    gray = cv2.cvtColor(sign, cv2.COLOR_BGR2GRAY)
    c = cv2.normalize(gray[int(.2 * S):int(.8 * S), int(.2 * S):int(.8 * S)].astype(np.float32),
                      None, 0, 1, cv2.NORM_MINMAX)
    hog = _HOG_SYMBOL.compute((cv2.resize(c, (40, 40)) * 255).astype(np.uint8)).ravel()
    thumb = cv2.resize(c, (24, 24), interpolation=cv2.INTER_AREA).ravel()
    return np.concatenate([hog, thumb]).astype(np.float32)


FEATURE_SETS = {
    "s1_signed_lbp": stage1_features,              # final stage 1
    "digit_v2": digit_features,                    # final stage 2
    "s1": s1,
    "s1_64": s1_64,
    "s1_lbp": s1_lbp,
    "s1_signed_lbpsqrt": lambda img, crop=CROP: s1_lbp(img, crop, signed=True, lbp_sqrt=True),
    "s1_redsigned_lbp": lambda img, crop=CROP: s1_lbp(img, crop, red_signed=True),
    "digit": digit,
    "symbol": symbol,
    "digit+symbol": lambda img, crop=CROP: np.concatenate([digit(img, crop), symbol(img, crop)]),
}
