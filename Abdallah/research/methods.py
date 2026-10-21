"""
methods.py — round 3 of alternatives: image clean-up, sign localisation, new feature
families and other classical classifiers. Pure building blocks; sweep.py wires them
into the same track-grouped screening as every earlier variant (stages clean3,
features3, families3, model3, features2c).

Image clean-up (on the cropped colour sign, before resizing)
    grayworld      colour constancy: scale B, G, R so their means are equal
    retinex_color  multi-scale retinex on each channel (removes slow illumination)
    inpaint_glare  find clipped, colourless pixels and fill them in (Telea inpainting)
    unsharp        sharpen (undo mild blur)
    nlmeans        non-local means denoising
Gray clean-up (on the 48x48 gray sign, before histogram equalisation)
    retinex        single-scale retinex
    wiener         Wiener deconvolution with an assumed Gaussian blur
Localisation
    hough_crop     crop around a Hough circle when one is found, else the fixed crop
Extra HOG channels
    blackhat       morphological black-hat: thin dark strokes (digits, arrow, cross)
    redclose       redness map after a morphological closing (bridges small gaps)
Feature blocks (name -> (function(sign, gray), L2-normalise?))
    gabor, glcm, dct, dsift, dsift_desc (for bag of words), hu_shape, canny, thumb_rgb
Speed 20 data
    transplant     paste the left digit of one speed sign into another
Training defects (round 4)
    realistic_defect  = pipeline.augment.training_defect (adopted into the pipeline)
Classifiers
    lda, lda_knn, qda, gnb, rf, adaboost, nearest_centroid, ridge, svm_ovr, vote3,
    fusion (one SVM per feature block), BoVW transformer (k-means codebook, fit per fold)
"""

import threading

import cv2
import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin
from sklearn.cluster import MiniBatchKMeans
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis, QuadraticDiscriminantAnalysis
from sklearn.ensemble import AdaBoostClassifier, RandomForestClassifier, VotingClassifier
from sklearn.linear_model import RidgeClassifier
from sklearn.multiclass import OneVsRestClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier, NearestCentroid
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from pipeline import augment as A
from pipeline.config import CROP
from pipeline.features import UNIFORM_LUT, lbp_histograms
from pipeline.images import crop_border, redness

_TLS = threading.local()             # OpenCV objects are created per thread


# ============================================================================ colour clean-up
def grayworld(bgr):
    f = bgr.astype(np.float32)
    m = f.reshape(-1, 3).mean(0) + 1e-6
    return np.clip(f * (m.mean() / m), 0, 255).astype(np.uint8)


def _ssr(ch, sigma):
    """Single-scale retinex: log(image) - log(blurred image) = reflectance, illumination removed."""
    ch = ch.astype(np.float32) + 1.0
    return np.log(ch) - np.log(cv2.GaussianBlur(ch, (0, 0), sigma))


def retinex_color(bgr):
    s = max(bgr.shape[:2])
    out = []
    for c in cv2.split(bgr):
        r = sum(_ssr(c, s * k) for k in (1 / 16, 1 / 4, 1 / 2)) / 3
        out.append(cv2.normalize(r, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8))
    return cv2.merge(out)


def inpaint_glare(bgr):
    """Glare = clipped (V >= 245) and colourless (S <= 40) pixels, grown by 1 px. If the grown
    mask covers 0-25% of the sign it is filled from its surroundings; larger areas are left
    alone (probably white paint). Brightness and saturation alone cannot tell glare from white
    paint, so this is a crude detector."""
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    mask = ((hsv[..., 2] >= 245) & (hsv[..., 1] <= 40)).astype(np.uint8)
    mask = cv2.dilate(mask, np.ones((3, 3), np.uint8))
    frac = mask.mean()                                  # checked AFTER growing (Codex review)
    if frac == 0 or frac > 0.25:
        return bgr
    return cv2.inpaint(bgr, mask, 3, cv2.INPAINT_TELEA)


def unsharp(bgr):
    blur = cv2.GaussianBlur(bgr, (0, 0), max(1.0, max(bgr.shape[:2]) / 48))
    return cv2.addWeighted(bgr, 1.6, blur, -0.6, 0)


def nlmeans(bgr):
    return cv2.fastNlMeansDenoisingColored(bgr, None, 6, 6, 5, 15)


CLEAN = {"grayworld": grayworld, "retinex_color": retinex_color, "inpaint_glare": inpaint_glare,
         "unsharp": unsharp, "nlmeans": nlmeans}


# ============================================================================ gray clean-up
def retinex_gray(gray):
    r = _ssr(gray, max(gray.shape) / 4)
    return cv2.normalize(r, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)


def wiener(gray, sigma=1.0, k=0.02):
    """Wiener deconvolution assuming a Gaussian blur of `sigma` px; k = noise-to-signal ratio."""
    p = 8
    f = np.pad(gray.astype(np.float32) / 255, p, mode="reflect")
    h, w = f.shape
    g1 = cv2.getGaussianKernel(9, sigma)
    psf = np.zeros((h, w), np.float32)
    psf[:9, :9] = g1 @ g1.T
    psf = np.roll(psf, (-4, -4), (0, 1))                 # kernel centre at (0, 0)
    H = np.fft.fft2(psf)
    out = np.real(np.fft.ifft2(np.fft.fft2(f) * np.conj(H) / (np.abs(H) ** 2 + k)))
    return (np.clip(out[p:-p, p:-p], 0, 1) * 255).astype(np.uint8)


GRAY_CLEAN = {"retinex": retinex_gray, "wiener": wiener}


# ============================================================================ localisation
def hough_crop(bgr, frac=CROP):
    """Crop around the sign's circle (Hough transform). The box keeps 0.875 x the radius,
    which matches what the fixed 15% crop keeps of a sign filling ~80% of the image.
    No circle, or an off-centre one, falls back to the fixed crop. There is no triangle check:
    a circle "found" inside a triangle sign is used too (12 of 25 triangles in a spot check)."""
    h, w = bgr.shape[:2]
    m = min(h, w)
    gray = cv2.medianBlur(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), 3)
    c = cv2.HoughCircles(gray, cv2.HOUGH_GRADIENT, dp=1, minDist=m, param1=100,
                         param2=max(8, m // 5), minRadius=int(.3 * m), maxRadius=int(.55 * m))
    if c is not None:
        x, y, r = c[0, 0]
        if abs(x - w / 2) < .15 * w and abs(y - h / 2) < .15 * h:
            half = 0.875 * r
            y0, y1 = int(max(0, y - half)), int(min(h, y + half))
            x0, x1 = int(max(0, x - half)), int(min(w, x + half))
            if y1 - y0 >= 8 and x1 - x0 >= 8:
                return bgr[y0:y1, x0:x1]
    return crop_border(bgr, frac)


# ============================================================================ extra HOG channels
_ELL9 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
_ELL5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))


def blackhat(gray):
    return cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, _ELL9)


def red_closed(sign):
    return cv2.morphologyEx(redness(sign), cv2.MORPH_CLOSE, _ELL5)


# ============================================================================ feature blocks
def _grid_means(a, grid):
    h, w = a.shape
    return np.array([a[gy * h // grid:(gy + 1) * h // grid, gx * w // grid:(gx + 1) * w // grid].mean()
                     for gy in range(grid) for gx in range(grid)], np.float32)


def _gabor_bank():
    bank = []
    for lam in (4.0, 8.0):                                # wavelengths in px (stroke scale, shape scale)
        for th in np.arange(4) * np.pi / 4:
            size = int(2 * round(1.5 * lam) + 1)
            even = cv2.getGaborKernel((size, size), 0.56 * lam, th, lam, 0.5, 0, ktype=cv2.CV_32F)
            odd = cv2.getGaborKernel((size, size), 0.56 * lam, th, lam, 0.5, np.pi / 2, ktype=cv2.CV_32F)
            bank.append((even - even.mean(), odd))
    return bank


_GABOR = _gabor_bank()


def gabor(sign, gray):
    """Gabor magnitude sqrt(even^2 + odd^2) for 2 wavelengths x 4 orientations, mean over a 4x4 grid -> 128."""
    g = gray.astype(np.float32) / 255
    return np.concatenate([_grid_means(np.sqrt(cv2.filter2D(g, -1, e) ** 2 + cv2.filter2D(g, -1, o) ** 2), 4)
                           for e, o in _GABOR])


_GLCM_OFFS = [(0, 1), (1, 0), (1, 1), (1, -1), (0, 2), (2, 0), (2, 2), (2, -2)]
_LV = 8
_I, _J = np.mgrid[0:_LV, 0:_LV].astype(np.float32)


def _glcm_props(q):
    h, w = q.shape
    out = []
    for dy, dx in _GLCM_OFFS:
        y0, y1, x0, x1 = max(0, -dy), h - max(0, dy), max(0, -dx), w - max(0, dx)
        a, b = q[y0:y1, x0:x1], q[y0 + dy:y1 + dy, x0 + dx:x1 + dx]
        P = np.bincount((a * _LV + b).ravel(), minlength=_LV * _LV).reshape(_LV, _LV).astype(np.float32)
        P = P + P.T
        P /= max(P.sum(), 1)
        d = _I - _J
        mu = (_I * P).sum()
        var = ((_I - mu) ** 2 * P).sum()
        out += [(P * d * d).sum(), (P * np.abs(d)).sum(), (P / (1 + d * d)).sum(),
                np.sqrt((P * P).sum()), ((_I - mu) * (_J - mu) * P).sum() / (var + 1e-6),
                -(P * np.log(P + 1e-9)).sum()]
    return out


def glcm(sign, gray):
    """Gray-level co-occurrence (Haralick) texture: 8 levels, 8 offsets, 6 statistics
    (contrast, dissimilarity, homogeneity, energy, correlation, entropy), whole sign + 2x2 cells -> 240."""
    q = (gray // (256 // _LV)).astype(np.int64)
    h, w = q.shape
    regions = [q] + [q[gy * h // 2:(gy + 1) * h // 2, gx * w // 2:(gx + 1) * w // 2]
                     for gy in range(2) for gx in range(2)]
    return np.array([v for r in regions for v in _glcm_props(r)], np.float32)


def dct(sign, gray):
    """Low-frequency 2-D DCT coefficients (10x10 corner of a 32x32 gray sign) -> 100."""
    g = cv2.resize(gray, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
    return cv2.dct(g)[:10, :10].ravel()


def _sift():
    s = getattr(_TLS, "sift", None)
    if s is None:
        s = _TLS.sift = cv2.SIFT_create()
    return s


def _dense_sift(gray, n, step, start, patch):
    """Upright SIFT on an n x n grid. OpenCV's descriptor spans 4 cells of 3 x (size / 2) px,
    i.e. 6 x the keypoint size, so size = patch / 6 gives a `patch`-pixel-wide descriptor."""
    kps = [cv2.KeyPoint(float(start + step * i), float(start + step * j), patch / 6, 0)
           for j in range(n) for i in range(n)]
    _, d = _sift().compute(gray, kps)
    assert d is not None and len(d) == n * n, "SIFT dropped keypoints"
    return d.ravel().astype(np.float32)


def dsift(sign, gray):
    """Upright SIFT descriptors on a fixed 4x4 grid (12 px apart, 12 px patches) -> 2048."""
    return _dense_sift(gray, 4, 12, 6, 12)


def dsift_desc(sign, gray):
    """6x6 grid of upright SIFT descriptors (12 px patches, 8 px apart), raw, for the
    bag-of-visual-words model -> 36 x 128."""
    return _dense_sift(gray, 6, 8, 4, 12)


def _mask_shape(mask):
    m = cv2.moments(mask, binaryImage=True)
    hu = cv2.HuMoments(m).ravel()
    hu = -np.sign(hu) * np.log10(np.abs(hu) + 1e-30) * (hu != 0)
    cs, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    shape = [0.0] * 4
    if cs:
        c = max(cs, key=cv2.contourArea)
        A, P = cv2.contourArea(c), cv2.arcLength(c, True)
        hull = cv2.contourArea(cv2.convexHull(c))
        verts = len(cv2.approxPolyDP(c, 0.04 * P, True)) if P > 0 else 0
        shape = [4 * np.pi * A / (P * P) if P > 0 else 0, A / hull if hull > 0 else 0,
                 min(verts, 10), A / mask.size]
    return np.r_[hu, shape, m["m00"] / mask.size]


def hu_shape(sign, gray):
    """Shape descriptors of 3 masks (red paint, blue paint, dark ink in the centre):
    7 log Hu moments + circularity, solidity, polygon corners, contour area, mask area -> 36."""
    red = (redness(sign) > 80).astype(np.uint8)
    f = sign.astype(np.float32)
    blue = (((f[..., 0] - np.maximum(f[..., 1], f[..., 2])) / (f.sum(2) + 1) * 3) > 0.31).astype(np.uint8)
    h, w = gray.shape
    ink = np.zeros_like(gray)
    c = gray[int(.15 * h):int(.85 * h), int(.15 * w):int(.85 * w)]
    _, m = cv2.threshold(c, 0, 1, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    ink[int(.15 * h):int(.85 * h), int(.15 * w):int(.85 * w)] = m
    return np.concatenate([_mask_shape(red), _mask_shape(blue), _mask_shape(ink)]).astype(np.float32)


def canny(sign, gray):
    """Canny edge density on a 6x6 grid -> 36."""
    return _grid_means(cv2.Canny(gray, 60, 160).astype(np.float32) / 255, 6)


def thumb_rgb(sign, gray):
    """Raw colour pixels of a 16x16 thumbnail -> 768 (the simplest possible baseline)."""
    return cv2.resize(sign, (16, 16), interpolation=cv2.INTER_AREA).ravel().astype(np.float32) / 255


def _grid_hist(codes, grid, bins):
    """Normalised histogram of integer `codes` in each cell of a grid x grid layout."""
    h, w = codes.shape
    out = []
    for gy in range(grid):
        for gx in range(grid):
            cell = codes[gy * h // grid:(gy + 1) * h // grid, gx * w // grid:(gx + 1) * w // grid]
            hist = np.bincount(cell.ravel(), minlength=bins).astype(np.float32)
            out.append(hist / max(hist.sum(), 1))
    return np.concatenate(out)


def ltp(sign, gray, radius=2, grid=4, t=5):
    """Local ternary patterns (Tan & Triggs): like LBP, but a neighbour within +-t gray levels of
    the centre counts as "same", so noise cannot flip it. The +1 and -1 halves are coded as two
    uniform-LBP patterns -> 2 x 59 bins x 16 cells = 1888. Replaces LBP (radius 2, 4x4 grid)."""
    r = radius
    g = gray.astype(np.int16)
    c = g[r:-r, r:-r]
    H, W = g.shape
    offs = [(-r, -r), (-r, 0), (-r, r), (0, r), (r, r), (r, 0), (r, -r), (0, -r)]
    up = np.zeros_like(c, dtype=np.uint8)
    lo = np.zeros_like(c, dtype=np.uint8)
    for i, (dy, dx) in enumerate(offs):
        n = g[r + dy:H - r + dy, r + dx:W - r + dx]
        up |= ((n >= c + t).astype(np.uint8) << i)
        lo |= ((n <= c - t).astype(np.uint8) << i)
    return np.concatenate([_grid_hist(UNIFORM_LUT[up], grid, 59), _grid_hist(UNIFORM_LUT[lo], grid, 59)])


def lpq(sign, gray, M=7, grid=4):
    """Local phase quantisation (Ojansivu & Heikkila), without the decorrelation step: the
    signs of the real and imaginary parts of 4 low-frequency Fourier coefficients in each M x M
    window give an 8-bit code. The phase of these coefficients is unchanged by a symmetric blur,
    which is why LPQ is used for blurred images. 256 bins x 16 cells = 4096. Replaces LBP."""
    f = gray.astype(np.float32) / 255
    x = np.arange(M, dtype=np.float32) - (M - 1) / 2
    c1, s1 = np.cos(2 * np.pi * x / M), -np.sin(2 * np.pi * x / M)     # exp(-2*pi*i*x/M) = c1 + i*s1
    one, zero = np.ones(M, np.float32), np.zeros(M, np.float32)
    # (kx, ky) as (real, imag) pairs for frequencies (a,0), (0,a), (a,a), (a,-a), a = 1/M
    freqs = [((c1, s1), (one, zero)), ((one, zero), (c1, s1)), ((c1, s1), (c1, s1)), ((c1, s1), (c1, -s1))]

    def sep(kx, ky):
        return cv2.sepFilter2D(f, cv2.CV_32F, kx, ky, borderType=cv2.BORDER_REFLECT) if kx.any() and ky.any() else 0

    code = np.zeros(f.shape, np.int64)
    bit = 0
    for (xr, xi), (yr, yi) in freqs:
        re = sep(xr, yr) - sep(xi, yi)
        im = sep(xr, yi) + sep(xi, yr)
        code |= (np.asarray(re) > 0).astype(np.int64) << bit
        code |= (np.asarray(im) > 0).astype(np.int64) << (bit + 1)
        bit += 2
    return _grid_hist(code, grid, 256)


BLOCKS = {"gabor": (gabor, True), "glcm": (glcm, False), "dct": (dct, False), "dsift": (dsift, True),
          "ltp": (ltp, True), "lpq": (lpq, True),
          "dsift_desc": (dsift_desc, False), "hu_shape": (hu_shape, False), "canny": (canny, False),
          "thumb_rgb": (thumb_rgb, False)}


# ============================================================================ stage-2 extras (digit)
def digit_extras(band01, left01, names):
    """Extra digit features for the Speed 20 vs 30 specialist. band01 / left01 are the
    equalised digit band and its left half as floats in [0, 1]."""
    left = (cv2.resize(left01, (32, 40)) * 255).astype(np.uint8)
    out = []
    for n in names:
        if n == "lbp":                       # texture of the whole band, 2x2 grid, radius 1
            out.append(lbp_histograms((band01 * 255).astype(np.uint8), radius=1, grid=2))
        elif n == "zoning":                  # classic OCR: ink density per zone + projections
            _, ink = cv2.threshold(left, 0, 1, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
            z = cv2.resize(ink.astype(np.float32), (4, 8), interpolation=cv2.INTER_AREA).ravel()
            out.append(np.concatenate([z, ink.mean(1)[::2], ink.mean(0)[::2]]))
        elif n == "gabor":
            g = left.astype(np.float32) / 255
            out.append(np.concatenate([_grid_means(np.sqrt(cv2.filter2D(g, -1, e) ** 2 +
                                                           cv2.filter2D(g, -1, o) ** 2), 2)
                                       for e, o in _GABOR]))
        elif n == "hu":
            _, ink = cv2.threshold(left, 0, 1, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
            out.append(_mask_shape(ink))
        else:
            raise ValueError(n)
    return np.concatenate(out).astype(np.float32)


# ============================================================================ Speed 20 data
def transplant(host, donor, crop=0.15, S=64, mode="match"):
    """Copy the LEFT digit of `donor` into `host`.

    Speed 20 has only 7 physical signs. Pasting their "2" into Speed 30 signs gives the
    "2" on many other signs, lightings and backgrounds, so the classifier cannot lean on
    the look of those 7 signs. Both images are cropped like the pipeline (15% border),
    brought to S x S, the box rows 20-80% / columns 10-50% (the left digit) is pasted,
    and the result is written back into the host at its own size. Training data only.
      mode="match":   per channel, the donor box gets the host box's mean and contrast
                      (so the new digit is as dark / bright as the old one), feathered edges
      mode="poisson": Poisson (seamless) cloning; keeps the donor's own contrast
    """
    def box(img):                                     # same rounding as pipeline.images.crop_border
        h, w = img.shape[:2]
        dy, dx = int(round(crop * h)), int(round(crop * w))
        return dy, h - dy, dx, w - dx

    hy0, hy1, hx0, hx1 = box(host)
    dy0, dy1, dx0, dx1 = box(donor)
    a = cv2.resize(host[hy0:hy1, hx0:hx1], (S, S), interpolation=cv2.INTER_CUBIC)
    b = cv2.resize(donor[dy0:dy1, dx0:dx1], (S, S), interpolation=cv2.INTER_CUBIC)
    y0, y1, x0, x1 = int(.2 * S), int(.8 * S), int(.1 * S), int(.5 * S)
    mask = np.zeros((S, S), np.uint8)
    mask[y0:y1, x0:x1] = 255
    if mode == "poisson":
        out = cv2.seamlessClone(b, a, mask, ((x0 + x1) // 2, (y0 + y1) // 2), cv2.NORMAL_CLONE)
    else:
        pa = a[y0:y1, x0:x1].reshape(-1, 3).astype(np.float32)
        pb = b[y0:y1, x0:x1].reshape(-1, 3).astype(np.float32)
        scale = pa.std(0) / (pb.std(0) + 1e-3)
        bb = (b.astype(np.float32) - pb.mean(0)) * scale + pa.mean(0)
        alpha = cv2.GaussianBlur(mask.astype(np.float32) / 255, (0, 0), 1.5)[..., None]
        out = np.clip(a * (1 - alpha) + bb * alpha, 0, 255).astype(np.uint8)
    res = host.copy()
    res[hy0:hy1, hx0:hx1] = cv2.resize(out, (hx1 - hx0, hy1 - hy0), interpolation=cv2.INTER_AREA)
    return res


# ============================================================================ realistic training defects (round 4, idea 1)
# Adopted: the recipe now lives in the pipeline (pipeline.augment.training_defect).
realistic_defect = A.training_defect


# ============================================================================ classifiers
def hellinger(X):
    """Square root of non-negative histogram features. Only a true Hellinger kernel map when the
    result is NOT standardised afterwards (the "sqrt, no scaler" screening variant)."""
    return np.sqrt(np.maximum(X, 0))


class BoVW(TransformerMixin, BaseEstimator):
    """Bag of visual words over dense SIFT. The k-means codebook is fit on the TRAINING rows
    only (inside each fold); each image becomes word counts over a 1x1 + 2x2 spatial pyramid,
    square-rooted (Hellinger)."""

    def __init__(self, k=100, grid=6, dim=128, max_desc=60000):
        self.k, self.grid, self.dim, self.max_desc = k, grid, dim, max_desc

    def fit(self, X, y=None):
        D = np.asarray(X, np.float32).reshape(-1, self.dim)
        if len(D) > self.max_desc:
            D = D[np.random.default_rng(0).choice(len(D), self.max_desc, replace=False)]
        self.km_ = MiniBatchKMeans(self.k, random_state=0, n_init=3, batch_size=4096).fit(D)
        return self

    def transform(self, X):
        n, g, h = len(X), self.grid, self.grid // 2
        words = self.km_.predict(np.asarray(X, np.float32).reshape(-1, self.dim)).reshape(n, g, g)
        regions = [(slice(0, g), slice(0, g))] + [(slice(a, a + h), slice(b, b + h))
                                                  for a in (0, h) for b in (0, h)]
        out = []
        for ry, rx in regions:
            w = words[:, ry, rx].reshape(n, -1)
            H = np.zeros((n, self.k), np.float32)
            np.add.at(H, (np.repeat(np.arange(n), w.shape[1]), w.ravel()), 1)
            out.append(H / w.shape[1])
        return np.sqrt(np.hstack(out))


class ExpertFusion(ClassifierMixin, BaseEstimator):
    """Late fusion: one scaler -> PCA -> RBF SVM per feature block (columns a:b), their
    one-vs-rest decision scores are summed and the highest total wins."""

    def __init__(self, blocks=((0, 1800), (1800, 3600), (3600, 4544)), C=10.0, pca=192,
                 class_weight="balanced"):
        self.blocks, self.C, self.pca, self.class_weight = blocks, C, pca, class_weight

    def fit(self, X, y):
        self.classes_ = np.unique(y)
        self.experts_ = []
        for a, b in self.blocks:
            steps = [StandardScaler()]
            if b - a > self.pca:
                steps.append(PCA(self.pca, svd_solver="randomized", random_state=0))
            steps.append(SVC(C=self.C, gamma="scale", class_weight=self.class_weight))
            self.experts_.append(make_pipeline(*steps).fit(X[:, a:b], y))
        return self

    def decision_function(self, X):
        total = 0
        for (a, b), m in zip(self.blocks, self.experts_):
            s = m.decision_function(X[:, a:b])
            total = total + (np.c_[-s, s] if s.ndim == 1 else s)
        return total

    def predict(self, X):
        return self.classes_[np.argmax(self.decision_function(X), 1)]


def make_classifier(name, C, cw, m):
    """Classifier `name`; it receives the same scaled (+ PCA) features as the RBF SVM."""
    if name == "lda":
        return LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")
    if name == "lda_knn":                    # Fisher projection to (classes - 1) dims, then 5-NN
        return make_pipeline(LinearDiscriminantAnalysis(), KNeighborsClassifier(5, weights="distance"))
    if name == "qda":
        return QuadraticDiscriminantAnalysis(reg_param=0.1)
    if name == "gnb":
        return GaussianNB()
    if name == "rf":
        return RandomForestClassifier(500, class_weight=cw, n_jobs=4, random_state=0)
    if name == "adaboost":
        return AdaBoostClassifier(DecisionTreeClassifier(max_depth=3), n_estimators=200,
                                  learning_rate=0.5, random_state=0)
    if name == "nearest_centroid":
        return NearestCentroid()
    if name == "ridge":
        return RidgeClassifier(alpha=10.0, class_weight=cw)
    if name == "svm_ovr":                    # true one-vs-rest (5 binary SVMs) instead of one-vs-one
        return OneVsRestClassifier(SVC(C=C, gamma="scale", class_weight=cw))
    if name == "vote3":                      # fixed in advance (not searched): SVM, LDA, forest
        return VotingClassifier([("svm", SVC(C=C, gamma="scale", class_weight=cw)),
                                 ("lda", LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")),
                                 ("rf", RandomForestClassifier(500, class_weight=cw, n_jobs=4, random_state=0))],
                                voting="hard")
    if name == "fusion":
        return ExpertFusion(m.get("blocks", ExpertFusion().blocks), C=C, class_weight=cw)
    raise ValueError(name)


CLASSIFIERS = ("lda", "lda_knn", "qda", "gnb", "rf", "adaboost", "nearest_centroid", "ridge",
               "svm_ovr", "vote3", "fusion")
