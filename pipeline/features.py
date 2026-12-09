"""
features.py — turn one sign image into the numbers the classifiers see.

Stage 1, all 5 classes: 4,544 numbers from the 48 x 48 sign
    1. signed HOG of the histogram-equalised gray image      1,800
    2. signed HOG of the redness map                         1,800
    3. LBP texture of the equalised gray image                  944
Stage 2, Speed 20 vs Speed 30 only: 6,000 numbers from the 64 x 64 sign
    4. HOG of the LEFT digit (the "2" or the "3")              432
    5. 24 x 14 thumbnail of the digit band                      336
    6. fine HOG of the sign centre                            2,916
    7. 24 x 24 thumbnail of the sign centre                     576
    8. the left digit aligned on the "0": HOG + thumbnail + profiles   1,548
    9. the aligned 12 x 16 digit thumbnail again, for the templates      192

HOG = histogram of edge directions in small cells. "Signed" = 18 directions over
0-360 degrees, so a dark-to-light edge differs from a light-to-dark one.
LBP = for each pixel, which of 8 neighbours is brighter, counted per cell.
Everything is deterministic, so running twice gives the same predictions.
"""

import cv2
import numpy as np

from .config import CROP, DIGIT_SIZE, SIGN_SIZE
from .images import prepare_sign, redness


def _hog(window, cell, bins, signed=False):
    """HOG with blocks of 2 x 2 cells moving one cell at a time (OpenCV's argument order)."""
    return cv2.HOGDescriptor(window, (2 * cell, 2 * cell), (cell, cell), (cell, cell), bins,
                             1, -1.0, 0, 0.2, False, 64, signed)


_HOG_SIGN = _hog((SIGN_SIZE, SIGN_SIZE), cell=8, bins=18, signed=True)    # 1,800 numbers
_HOG_DIGIT = _hog((32, 40), cell=8, bins=9)                              #   432
_HOG_CENTRE = _hog((40, 40), cell=4, bins=9)                             # 2,916


# ----------------------------------------------------------------------------- LBP texture
def _uniform_lut():
    """Map each 8-bit LBP code to one of the 58 "uniform" patterns (at most 2 bit flips
    around the circle: edges, corners, line ends) or to bin 58 for everything else."""
    lut = np.full(256, 58, np.uint8)
    k = 0
    for v in range(256):
        bits = [(v >> i) & 1 for i in range(8)]
        if sum(bits[i] != bits[(i + 1) % 8] for i in range(8)) <= 2:
            lut[v] = k
            k += 1
    return lut


UNIFORM_LUT = _uniform_lut()


def lbp_histograms(gray, radius=2, grid=4):
    """Compare each pixel with its 8 neighbours on a square `radius` px out (diagonals are
    radius * 1.41 px away; no interpolation, unlike circular LBP). 1 = neighbour as bright or
    brighter. Count the 59 pattern types in each cell of a grid x grid layout -> 59 * grid^2."""
    r = radius
    g = gray.astype(np.int16)
    centre = g[r:-r, r:-r]
    H, W = g.shape
    neighbours = [(-r, -r), (-r, 0), (-r, r), (0, r), (r, r), (r, 0), (r, -r), (0, -r)]
    code = np.zeros_like(centre, dtype=np.uint8)
    for i, (dy, dx) in enumerate(neighbours):
        code |= (g[r + dy:H - r + dy, r + dx:W - r + dx] >= centre).astype(np.uint8) << i
    patterns = UNIFORM_LUT[code]
    h, w = patterns.shape
    grid_y, grid_x = (grid, grid) if isinstance(grid, int) else grid
    hists = []
    for gy in range(grid_y):
        for gx in range(grid_x):
            cell = patterns[gy * h // grid_y:(gy + 1) * h // grid_y, gx * w // grid_x:(gx + 1) * w // grid_x]
            hist = np.bincount(cell.ravel(), minlength=59).astype(np.float32)
            hists.append(hist / max(hist.sum(), 1))
    e = np.concatenate(hists)
    return e / (np.linalg.norm(e) + 1e-6) * np.sqrt(len(e))     # same overall scale as a HOG block


# ----------------------------------------------------------------------------- stage 1
def stage1_features(img, crop=CROP):
    """Shape, colour and texture of the whole sign -> 4,544 numbers."""
    sign = prepare_sign(img, SIGN_SIZE, crop, cv2.INTER_AREA)
    gray = cv2.equalizeHist(cv2.cvtColor(sign, cv2.COLOR_BGR2GRAY))    # stretch dark / washed-out photos
    return np.concatenate([_HOG_SIGN.compute(gray).ravel(),
                           _HOG_SIGN.compute(redness(sign)).ravel(),
                           lbp_histograms(gray)]).astype(np.float32)


# ----------------------------------------------------------------------------- stage 2
def _unit(a):
    """Stretch to the range 0..1 (min -> 0, max -> 1)."""
    return cv2.normalize(a.astype(np.float32), None, 0, 1, cv2.NORM_MINMAX)


def _u8(a01):
    return (a01 * 255).astype(np.uint8)


def digit_features(img, crop=CROP):
    """The digits and the centre symbol, zoomed in -> 4,260 numbers.

    Speed 20 and Speed 30 differ only in the left digit, so it gets its own HOG.
    """
    S = DIGIT_SIZE
    sign = prepare_sign(img, S, crop, cv2.INTER_CUBIC)                 # cubic: most signs are enlarged
    gray = cv2.cvtColor(sign, cv2.COLOR_BGR2GRAY)

    band = _unit(cv2.equalizeHist(gray[int(.2 * S):int(.8 * S), int(.08 * S):int(.92 * S)]))  # digit band
    left = band[:, :band.shape[1] // 2 + 2]                            # left digit, +2 px margin
    left_hog = _HOG_DIGIT.compute(_u8(cv2.resize(left, (32, 40)))).ravel()
    band_thumb = cv2.resize(band, (24, 14), interpolation=cv2.INTER_AREA).ravel()

    centre = _unit(gray[int(.2 * S):int(.8 * S), int(.2 * S):int(.8 * S)])   # digits or truck/car
    centre_hog = _HOG_CENTRE.compute(_u8(cv2.resize(centre, (40, 40)))).ravel()
    centre_thumb = cv2.resize(centre, (24, 24), interpolation=cv2.INTER_AREA).ravel()

    return np.concatenate([left_hog, band_thumb, centre_hog, centre_thumb]).astype(np.float32)


# ----------------------------------------------------------------------------- stage 2: the digit aligned on the "0"
# Speed 20 and Speed 30 share the "0". Finding the "0" first and measuring the left digit from it
# puts the left digit in the same place every time, even when the sign is off-centre.
_HOG_ANCHOR = _hog((24, 32), cell=4, bins=9)                                  # 1,260
_HOG_ANCHOR_SIGNED = _hog((24, 32), cell=4, bins=18, signed=True)            # 2,520 (Ali / George)
_INK_KERNEL = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13))


def _zero_templates():
    """Three sizes of a soft ring shaped like the "0"."""
    out = []
    for w, h in ((13, 23), (15, 27), (17, 31)):
        yy, xx = np.mgrid[-h // 2 + 1:h // 2 + 1, -w // 2 + 1:w // 2 + 1].astype(np.float32)
        radius = np.hypot(xx / (w * .33), yy / (h * .42))
        out.append(np.exp(-.5 * ((radius - 1.0) / .22) ** 2).astype(np.float32))
    return out


_ZERO_TEMPLATES = _zero_templates()


def aligned_left_digit(img, crop=CROP):
    """The left digit as a 24 x 32 "ink" image (0..1), placed relative to the "0".

    1. black-hat filter: keeps the dark strokes (the digits), drops the white background
    2. find the "0" in the right half by matching the three ring templates
       (a small penalty for being far from the usual place stops an occluder from winning)
    3. cut out the left digit at a fixed offset and scale from the "0"
    """
    sign = prepare_sign(img, DIGIT_SIZE, crop, cv2.INTER_CUBIC)
    gray = cv2.cvtColor(sign, cv2.COLOR_BGR2GRAY)
    ink = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, _INK_KERNEL).astype(np.float32)
    right = ink[12:54, 30:58]
    best = (.28, 42.0, 33.0, 1.0)                       # (score, centre x, centre y, scale); default = usual place
    for template in _ZERO_TEMPLATES:
        h, w = template.shape
        scores = cv2.matchTemplate(right, template, cv2.TM_CCOEFF_NORMED)
        yy, xx = np.indices(scores.shape)
        cx, cy = xx + 30 + w // 2, yy + 12 + h // 2
        scores -= .002 * ((cx - 42) ** 2 + (cy - 33) ** 2)
        _, score, _, (x, y) = cv2.minMaxLoc(scores)
        if score > best[0]:
            best = (score, float(cx[y, x]), float(cy[y, x]), h / 27.0)
    _, cx, cy, scale = best
    left = cx - 17 * scale
    sampling = np.float32([[scale, 0, left - 11.5 * scale], [0, scale, cy - 15.5 * scale]])
    aligned = cv2.warpAffine(ink, sampling, (24, 32), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
    return np.clip(aligned / max(4.0, np.percentile(aligned, 95)), 0, 1)


INK_DIMS = 192          # the last 192 stage-2 numbers: the 12 x 16 digit thumbnail the templates compare


def stage2_features(img, crop=CROP):
    """Everything the Speed 20 vs 30 decision uses -> 6,000 numbers.

    4,260  digit_features (above)
    1,548  the aligned left digit: HOG 1,260 + 12 x 16 thumbnail 192 + row / column profiles 96
      192  the same 12 x 16 thumbnail again, for the digit templates (classifier.DigitTemplates)
    """
    aligned = aligned_left_digit(img, crop)
    thumb = cv2.resize(aligned, (12, 16), interpolation=cv2.INTER_AREA)
    return np.concatenate([digit_features(img, crop),
                           _HOG_ANCHOR.compute(np.uint8(aligned * 255)).ravel(),
                           thumb.ravel(),
                           thumb.reshape(16, 3, 4).mean(axis=2).ravel(),
                           thumb.reshape(4, 4, 12).mean(axis=1).ravel(),
                           thumb.ravel()]).astype(np.float32)


def _silhouette_profiles(thumb):
    """Per-row left edge, right edge and horizontal centre of mass of the 12 x 16 ink -> 48 numbers."""
    h, w = thumb.shape
    xs = np.linspace(0.0, 1.0, w, dtype=np.float32)
    left_edge = np.ones(h, dtype=np.float32)
    right_edge = np.zeros(h, dtype=np.float32)
    com = np.full(h, 0.5, dtype=np.float32)
    for r in range(h):
        row = thumb[r]
        s = float(row.sum())
        if s > 1e-4:
            com[r] = float((row * xs).sum() / s)
        active = np.flatnonzero(row >= 0.25)
        if len(active):
            left_edge[r] = xs[active[0]]
            right_edge[r] = xs[active[-1]]
    return np.concatenate([left_edge, right_edge, com])


def pair_features(img, crop=CROP):
    """Both Speed 20 vs 30 feature vectors of one image, sharing the work:
    stage2_features (6,000, above) and the Ali / George digit features (7,824):
    4,260 digit_features + the aligned left digit as signed 18-bin HOG 2,520, LBP (radius 1, 4 x 3 grid) 708,
    12 x 16 thumbnail 192, row / column profiles 96, silhouette profiles 48."""
    aligned = aligned_left_digit(img, crop)
    aligned_u8 = np.uint8(aligned * 255)
    thumb = cv2.resize(aligned, (12, 16), interpolation=cv2.INTER_AREA)
    digit = digit_features(img, crop)
    profiles = [thumb.reshape(16, 3, 4).mean(axis=2).ravel(), thumb.reshape(4, 4, 12).mean(axis=1).ravel()]
    s2 = np.concatenate([digit, _HOG_ANCHOR.compute(aligned_u8).ravel(), thumb.ravel(), *profiles, thumb.ravel()])
    ag = np.concatenate([digit, _HOG_ANCHOR_SIGNED.compute(aligned_u8).ravel(),
                         lbp_histograms(aligned_u8, radius=1, grid=(4, 3)), thumb.ravel(), *profiles,
                         _silhouette_profiles(thumb)])
    return s2.astype(np.float32), ag.astype(np.float32)
