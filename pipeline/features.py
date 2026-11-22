"""
features.py — turn one sign image into the numbers the classifiers see.

Stage 1, all 5 classes: 4,544 numbers from the 48 x 48 sign
    1. signed HOG of the histogram-equalised gray image      1,800
    2. signed HOG of the redness map                         1,800
    3. LBP texture of the equalised gray image                  944
Stage 2, Speed 20 vs Speed 30 only: 4,260 numbers from the 64 x 64 sign
    4. HOG of the LEFT digit (the "2" or the "3")              432
    5. 24 x 14 thumbnail of the digit band                      336
    6. fine HOG of the sign centre                            2,916
    7. 24 x 24 thumbnail of the sign centre                     576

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
    hists = []
    for gy in range(grid):
        for gx in range(grid):
            cell = patterns[gy * h // grid:(gy + 1) * h // grid, gx * w // grid:(gx + 1) * w // grid]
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
