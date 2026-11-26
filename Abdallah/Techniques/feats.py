"""
feats.py - parametric feature builder for the technique search.

A feature recipe is a dict (stored as a string key in the results), e.g.
    {"crop": .15, "size": 48, "contrast": "eq", "denoise": None,
     "blocks": [("hog", "gray", 8, 18, True), ("hog", "red", 8, 18, True), ("lbp", 2, 4)]}
build(recipe) returns feature_fn(img, crop=...) -> float32 vector.

Blocks (channel = gray | red | sat | laba | labb | hue_red | blackhat | ring):
    ("hog", channel, cell, bins, signed)
    ("lbp", radius, grid)             uniform LBP on the contrast-fixed gray
    ("ltp", radius, grid, t)          local ternary patterns (two LBP halves)
    ("chist", space, bins, grid)      colour histogram per cell (hsv | lab | rgb)
    ("gabor", n_freq, n_orient, grid) mean |response| per cell
    ("hu",)                           Hu moments of the red mask and the dark ink mask
    ("zernike", order)                Zernike moments of the equalised gray (in a disc)
    ("thumb", channel, side)          small resized image
    ("proj", channel, n)              row and column ink projections
The whole recipe reproduces pipeline.features.stage1_features with the default dict
(checked in check_base()).
"""
import functools
import math

import cv2
import numpy as np

from pipeline.features import UNIFORM_LUT, lbp_histograms, _hog
from pipeline.images import crop_border, redness, to_bgr

BASE = {"crop": .15, "size": 48, "contrast": "eq", "denoise": None, "align": None,
        "blocks": [("hog", "gray", 8, 18, True), ("hog", "red", 8, 18, True), ("lbp", 2, 4)]}


def recipe(**kw):
    r = dict(BASE)
    r.update(kw)
    return r


def key(r):
    return repr(sorted((k, v) for k, v in r.items()))


@functools.lru_cache(maxsize=64)
def _hog_desc(size, cell, bins, signed):
    return _hog((size, size), cell, bins, signed)


def _contrast(gray, how):
    if how in (None, "none"):
        return gray
    if how == "eq":
        return cv2.equalizeHist(gray)
    if how.startswith("clahe"):                          # clahe:<clip>:<tile>
        _, clip, tile = how.split(":")
        return cv2.createCLAHE(float(clip), (int(tile), int(tile))).apply(gray)
    if how == "stretch":
        lo, hi = np.percentile(gray, (2, 98))
        return np.clip((gray.astype(np.float32) - lo) * 255 / max(hi - lo, 1), 0, 255).astype(np.uint8)
    if how == "eqclahe":
        return cv2.createCLAHE(2.0, (4, 4)).apply(cv2.equalizeHist(gray))
    if how.startswith("eqclahe:"):                       # eqclahe:<clip>:<tile>  (equalise, then CLAHE)
        _, clip, tile = how.split(":")
        return cv2.createCLAHE(float(clip), (int(tile), int(tile))).apply(cv2.equalizeHist(gray))
    raise ValueError(how)


def _denoise(bgr, how):
    if how is None:
        return bgr
    if how == "median":
        return cv2.medianBlur(bgr, 3)
    if how == "bilateral":
        return cv2.bilateralFilter(bgr, 5, 30, 5)
    if how == "gauss":
        return cv2.GaussianBlur(bgr, (3, 3), 0.7)
    if how == "unsharp":
        b = cv2.GaussianBlur(bgr, (0, 0), 1.0)
        return cv2.addWeighted(bgr, 1.6, b, -0.6, 0)
    raise ValueError(how)


def _align(bgr, how):
    """'red': shift the crop so the redness centre of mass is in the middle (scale unchanged)."""
    if how is None:
        return bgr
    r = redness(bgr).astype(np.float32)
    m = cv2.moments(r)
    if m["m00"] < 1e-3 * r.size * 255:
        return bgr
    h, w = r.shape
    dx, dy = w / 2 - m["m10"] / m["m00"], h / 2 - m["m01"] / m["m00"]
    lim = 0.08 * w
    dx, dy = float(np.clip(dx, -lim, lim)), float(np.clip(dy, -lim, lim))
    M = np.float32([[1, 0, dx], [0, 1, dy]])
    return cv2.warpAffine(bgr, M, (w, h), borderMode=cv2.BORDER_REPLICATE)


def _channel(sign, gray, name):
    if name == "gray":
        return gray
    if name == "red":
        return redness(sign)
    if name == "sat":
        return cv2.cvtColor(sign, cv2.COLOR_BGR2HSV)[..., 1]
    if name in ("laba", "labb"):
        lab = cv2.cvtColor(sign, cv2.COLOR_BGR2LAB)
        return lab[..., 1 if name == "laba" else 2]
    if name == "blue":
        f = sign.astype(np.float32)
        v = (f[..., 0] - np.maximum(f[..., 1], f[..., 2])) / (f.sum(2) + 1) * 3
        return (np.clip(v, 0, 1) * 255).astype(np.uint8)
    if name == "blackhat":
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        return cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, k)
    if name == "tophat":
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        return cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, k)
    raise ValueError(name)


def _ltp(gray, r, grid, t):
    g = gray.astype(np.int16)
    c = g[r:-r, r:-r]
    H, W = g.shape
    nb = [(-r, -r), (-r, 0), (-r, r), (0, r), (r, r), (r, 0), (r, -r), (0, -r)]
    up = np.zeros_like(c, np.uint8)
    lo = np.zeros_like(c, np.uint8)
    for i, (dy, dx) in enumerate(nb):
        n = g[r + dy:H - r + dy, r + dx:W - r + dx]
        up |= (n >= c + t).astype(np.uint8) << i
        lo |= (n <= c - t).astype(np.uint8) << i
    out = []
    for code in (up, lo):
        p = UNIFORM_LUT[code]
        h, w = p.shape
        for gy in range(grid):
            for gx in range(grid):
                cell = p[gy * h // grid:(gy + 1) * h // grid, gx * w // grid:(gx + 1) * w // grid]
                hist = np.bincount(cell.ravel(), minlength=59).astype(np.float32)
                out.append(hist / max(hist.sum(), 1))
    e = np.concatenate(out)
    return e / (np.linalg.norm(e) + 1e-6) * np.sqrt(len(e))


def _grid_cells(a, grid):
    h, w = a.shape[:2]
    for gy in range(grid):
        for gx in range(grid):
            yield a[gy * h // grid:(gy + 1) * h // grid, gx * w // grid:(gx + 1) * w // grid]


def _chist(sign, space, bins, grid):
    if space == "hsv":
        c = cv2.cvtColor(sign, cv2.COLOR_BGR2HSV)
        rng = [(0, 180), (0, 256), (0, 256)]
    elif space == "lab":
        c = cv2.cvtColor(sign, cv2.COLOR_BGR2LAB)
        rng = [(0, 256)] * 3
    else:
        c = sign
        rng = [(0, 256)] * 3
    out = []
    for cell in _grid_cells(c, grid):
        for ch in range(3):
            h = np.histogram(cell[..., ch], bins, rng[ch])[0].astype(np.float32)
            out.append(h / max(h.sum(), 1))
    e = np.concatenate(out)
    return e / (np.linalg.norm(e) + 1e-6) * np.sqrt(len(e))


@functools.lru_cache(maxsize=8)
def _gabor_bank(nf, no, size):
    ks = []
    for f in range(nf):
        lam = 4.0 * (1.6 ** f)
        for o in range(no):
            th = math.pi * o / no
            k = cv2.getGaborKernel((11, 11), 0.56 * lam, th, lam, 0.5, 0, ktype=cv2.CV_32F)
            ks.append(k - k.mean())
    return ks


def _gabor(gray, nf, no, grid):
    g = gray.astype(np.float32) / 255
    out = []
    for k in _gabor_bank(nf, no, gray.shape[0]):
        r = np.abs(cv2.filter2D(g, -1, k))
        out.extend(c.mean() for c in _grid_cells(r, grid))
    e = np.array(out, np.float32)
    return e / (np.linalg.norm(e) + 1e-6) * np.sqrt(len(e))


def _hu(sign, gray):
    red = (redness(sign) > 60).astype(np.uint8)
    ink = (gray < np.percentile(gray, 25)).astype(np.uint8)
    out = []
    for m in (red, ink):
        h = cv2.HuMoments(cv2.moments(m, True)).ravel()
        out.append(-np.sign(h) * np.log10(np.abs(h) + 1e-30))
    return np.clip(np.concatenate(out), -40, 40).astype(np.float32) / 10


@functools.lru_cache(maxsize=4)
def _zernike_basis(n_max, size):
    yy, xx = np.mgrid[:size, :size].astype(np.float64)
    x = (2 * xx - size + 1) / size
    y = (2 * yy - size + 1) / size
    rho, th = np.hypot(x, y), np.arctan2(y, x)
    mask = rho <= 1
    basis = []
    for n in range(n_max + 1):
        for m in range(0, n + 1):
            if (n - m) % 2:
                continue
            R = np.zeros_like(rho)
            for s in range((n - m) // 2 + 1):
                R += ((-1) ** s * math.factorial(n - s) /
                      (math.factorial(s) * math.factorial((n + m) // 2 - s) * math.factorial((n - m) // 2 - s))) * rho ** (n - 2 * s)
            basis.append((R * np.exp(-1j * m * th) * mask).astype(np.complex64))
    return np.stack(basis)


def _zernike(gray, order):
    g = cv2.resize(gray, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
    B = _zernike_basis(order, 32)
    z = np.abs((B * g[None]).sum((1, 2))) / (g.sum() + 1e-6)
    return (z * 10).astype(np.float32)


def _proj(ch, n):
    a = ch.astype(np.float32) / 255
    r = cv2.resize(a.mean(1, keepdims=True), (1, n), interpolation=cv2.INTER_AREA).ravel()
    c = cv2.resize(a.mean(0, keepdims=True), (n, 1), interpolation=cv2.INTER_AREA).ravel()
    return np.concatenate([r, c]) * 4


def build(r):
    size = r["size"]

    def fn(img, crop=None):
        c = r["crop"] if crop is None else round(r["crop"] + (crop - 0.15), 6)   # multi-crop copies keep their offset (rounded: 0.18 must stay 0.18)
        sign = cv2.resize(crop_border(to_bgr(img), c), (size, size), interpolation=cv2.INTER_AREA)
        sign = _align(_denoise(sign, r["denoise"]), r.get("align"))
        gray = _contrast(cv2.cvtColor(sign, cv2.COLOR_BGR2GRAY), r["contrast"])
        out = []
        for b in r["blocks"]:
            t = b[0]
            if t == "hog":
                _, ch, cell, bins, signed = b
                out.append(_hog_desc(size, cell, bins, signed).compute(_channel(sign, gray, ch)).ravel())
            elif t == "lbp":
                out.append(lbp_histograms(gray, b[1], b[2]))
            elif t == "ltp":
                out.append(_ltp(gray, b[1], b[2], b[3]))
            elif t == "chist":
                out.append(_chist(sign, b[1], b[2], b[3]))
            elif t == "gabor":
                out.append(_gabor(gray, b[1], b[2], b[3]))
            elif t == "hu":
                out.append(_hu(sign, gray))
            elif t == "zernike":
                out.append(_zernike(gray, b[1]))
            elif t == "thumb":
                out.append(cv2.resize(_channel(sign, gray, b[1]), (b[2], b[2]), interpolation=cv2.INTER_AREA).ravel() / 64.0)
            elif t == "proj":
                out.append(_proj(_channel(sign, gray, b[1]), b[2]))
            else:
                raise ValueError(t)
        return np.concatenate([np.asarray(o, np.float32).ravel() for o in out])
    return fn


def check_base(n=50):
    from exploration.common import photos
    from pipeline.features import stage1_features
    ims = photos()[0]
    f = build(BASE)
    return max(float(np.abs(f(ims[i]) - stage1_features(ims[i])).max()) for i in range(0, 6960, 6960 // n))
