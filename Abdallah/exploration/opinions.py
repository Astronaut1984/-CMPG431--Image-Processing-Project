"""
opinions.py - "opinions" for the Speed 20 vs Speed 30 decision, screened by pair_screen.py.

An opinion = a feature function + a model that gives one score per photo, POSITIVE = Speed 30.
Today's referee uses two opinions: stage 1's own 20-vs-30 score ('s1pair') and the digit
specialist ('digit'), weighed by a logistic combiner. Any set of opinions can be combined.

Each entry of OPINIONS is a dict:
    feature(img, crop=0.15) -> 1-D vector  (None for 'meta' opinions computed per photo)
    fit(X, rows, labels, ctx) -> model     (ctx: per-row 'src', 'kind', 'group', 'y' arrays;
                                            labels = ctx['y'][rows])
    score(model, X, rows) -> scores
    labels: which classes' training copies it needs (PAIR for all pair opinions)
"""
import cv2
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier

from exploration.common import LeanPCA, LeanSVM, PAIR
from pipeline import features as F
from pipeline.images import prepare_sign
from research import exp_digit_anchor as ANC
from research import methods as M

OPINIONS = {}


def opinion(name, feature, fit=None, score=None, labels=PAIR, about=""):
    OPINIONS[name] = dict(name=name, feature=feature, labels=labels, about=about,
                          fit=fit or svm_fit(192), score=score or svm_score)


def svm_fit(k=192, C=10.0, **kw):
    def fit(X, rows, labels, ctx):
        return LeanSVM(k=k, C=C, **kw).fit(X, rows, labels)
    return fit


def svm_score(model, X, rows):
    return model.decision_function(X, rows)


# ----------------------------------------------------------------------------- today's two opinions
def s1_feat(img, crop=0.15):
    return F.stage1_features(img, crop)


def digit_feat(img, crop=0.15):
    return F.digit_features(img, crop)


opinion("s1pair", s1_feat, about="binary SVM on stage-1 features of 20/30 rows (proxy of stage 1's own pair score)")
opinion("digit", digit_feat, about="today's digit specialist")


# ----------------------------------------------------------------------------- earlier research leads
def anchor_feat(img, crop=0.15):
    """The zero-aligned left digit (research/exp_digit_anchor.py) WITHOUT the base digit block."""
    aligned = ANC.left_ink(img, crop)
    hog = ANC.ANCHOR_HOG.compute(np.uint8(aligned * 255)).ravel()
    thumb = cv2.resize(aligned, (12, 16), interpolation=cv2.INTER_AREA)
    rows_ = thumb.reshape(16, 3, 4).mean(axis=2)
    cols_ = thumb.reshape(4, 4, 12).mean(axis=1)
    return np.concatenate([hog, thumb.ravel(), rows_.ravel(), cols_.ravel()]).astype(np.float32)


opinion("anchor", anchor_feat, fit=svm_fit(128), about="zero-aligned left digit (earlier session's lead)")


def ink_thumb(img, crop=0.15):
    return cv2.resize(ANC.left_ink(img, crop), (12, 16), interpolation=cv2.INTER_AREA).ravel().astype(np.float32)


class _Templates:
    """Occlusion-tolerant template match of the aligned left digit (research/exp_digit_templates)."""

    def __init__(self, X, rows, labels, ctx):
        from research.exp_digit_templates import TemplateMatcher
        o = rows[ctx["kind"][rows] == "orig"]
        self.m = TemplateMatcher(np.asarray(X[o], np.float32), labels[np.isin(rows, o)], ctx["group"][o])


opinion("templates", ink_thumb,
        fit=lambda X, rows, labels, ctx: _Templates(X, rows, labels, ctx),
        score=lambda m, X, rows: m.m.decision_function(np.asarray(X[rows], np.float32)),
        about="occlusion-tolerant templates of the aligned left digit (earlier session)")

_HOG48S = F._hog((48, 48), cell=8, bins=18, signed=True)


def blackhat_feat(img, crop=0.15):
    sign = prepare_sign(img, 48, crop, cv2.INTER_AREA)
    gray = cv2.equalizeHist(cv2.cvtColor(sign, cv2.COLOR_BGR2GRAY))
    return _HOG48S.compute(M.blackhat(gray)).ravel()


opinion("blackhat", blackhat_feat, about="signed HOG of the black-hat (thin dark strokes) of the whole sign (round-3 Q5)")


# ----------------------------------------------------------------------------- new opinions
def _lin_fit(k=192, C=0.05):
    def fit(X, rows, labels, ctx):
        p = LeanPCA(k).fit(X, rows)
        Z = p.transform(X, rows)
        sd = Z.std(0) + 1e-6
        lr = LogisticRegression(C=C, class_weight="balanced", max_iter=3000).fit(Z / sd, labels)
        return (p, sd, lr)
    return fit


def _lin_score(m, X, rows):
    p, sd, lr = m
    return lr.decision_function(p.transform(X, rows) / sd)


opinion("digit_lr", digit_feat, fit=_lin_fit(), score=_lin_score, about="linear (logistic) digit specialist")
opinion("anchor_lr", anchor_feat, fit=_lin_fit(128), score=_lin_score, about="linear model on the aligned digit")


def _knn_fit(k=64, n=15):
    def fit(X, rows, labels, ctx):
        o = rows[ctx["kind"][rows] != "extra"]                  # originals + crops, no defect copies
        p = LeanPCA(k).fit(X, rows)
        Z = p.transform(X, o)
        sd = Z.std(0) + 1e-6
        knn = KNeighborsClassifier(n_neighbors=n, weights="distance").fit(Z / sd, ctx["y"][o])
        return (p, sd, knn)
    return fit


def _knn_score(m, X, rows):
    p, sd, knn = m
    pr = knn.predict_proba(p.transform(X, rows) / sd)[:, 1]
    return np.log((pr + .02) / (1.02 - pr))


opinion("anchor_knn", anchor_feat, fit=_knn_fit(), score=_knn_score, about="15-NN vote on the aligned digit (PCA 64)")


# Robust part voting: the left-digit window is cut into patches; each patch gets its own linear
# model; the photo's score is the MEDIAN of the patch scores, so a few occluded patches cannot
# overturn the others.
_PATCH_HOG = F._hog((16, 16), cell=8, bins=9)


def patch_feat(img, crop=0.15):
    a = np.uint8(ANC.left_ink(img, crop) * 255)                 # 24 x 32 aligned left digit
    pads = cv2.copyMakeBorder(a, 4, 4, 4, 4, cv2.BORDER_CONSTANT, value=0)   # 32 x 40
    out = []
    for yy in range(0, 40 - 16 + 1, 8):
        for xx in range(0, 32 - 16 + 1, 8):
            out.append(_PATCH_HOG.compute(pads[yy:yy + 16, xx:xx + 16]).ravel())
    return np.concatenate(out).astype(np.float32)              # 4 x 3 patches x 36 = 432


class _PatchVote:
    def __init__(self, X, rows, labels, ctx, n_patch=12, d=36):
        A = np.asarray(X[rows], np.float32).reshape(len(rows), n_patch, d)
        self.models = []
        for j in range(n_patch):
            Z = A[:, j]
            mu, sd = Z.mean(0), Z.std(0) + 1e-6
            lr = LogisticRegression(C=0.1, class_weight="balanced", max_iter=2000).fit((Z - mu) / sd, labels)
            self.models.append((mu, sd, lr))
        self.n, self.d = n_patch, d

    def score(self, X, rows):
        A = np.asarray(X[rows], np.float32).reshape(len(rows), self.n, self.d)
        s = np.stack([lr.decision_function((A[:, j] - mu) / sd) for j, (mu, sd, lr) in enumerate(self.models)], 1)
        return np.median(s, axis=1)


opinion("patchvote", patch_feat, fit=lambda X, rows, labels, ctx: _PatchVote(X, rows, labels, ctx),
        score=lambda m, X, rows: m.score(X, rows),
        about="median of 12 per-patch linear votes on the aligned digit (occlusion-robust)")


# Digit specialist at a larger zoom (80 px; round-1 sweep: zoom 80 helped a little alone).
def digit80_feat(img, crop=0.15):
    S = 80
    sign = prepare_sign(img, S, crop, cv2.INTER_CUBIC)
    gray = cv2.cvtColor(sign, cv2.COLOR_BGR2GRAY)
    band = F._unit(cv2.equalizeHist(gray[int(.2 * S):int(.8 * S), int(.08 * S):int(.92 * S)]))
    left = band[:, :band.shape[1] // 2 + 2]
    left_hog = F._HOG_DIGIT.compute(F._u8(cv2.resize(left, (32, 40)))).ravel()
    centre = F._unit(gray[int(.2 * S):int(.8 * S), int(.2 * S):int(.8 * S)])
    centre_hog = F._HOG_CENTRE.compute(F._u8(cv2.resize(centre, (40, 40)))).ravel()
    return np.concatenate([left_hog, centre_hog]).astype(np.float32)


opinion("digit80", digit80_feat, about="digit + centre HOG at 80 px zoom")


# Meta opinion: how big the photo is (small photos fail ~10x as often). Lets the combiner learn
# to trust each opinion differently on tiny photos (used with interactions in pair_screen).
def size_of(img):
    return float(np.log(min(img.shape[:2])))


OPINIONS["logsize"] = dict(name="logsize", feature=None, meta=size_of, labels=PAIR,
                           about="log of the photo's smaller side (combiner input only)")


# ----------------------------------------------------------------------------- batch 2
def _windows(img, crop=0.15):
    """Black-hat ink of the sign (64 px), the zero found by the anchor's template match, and two
    aligned 24 x 32 windows: the left digit and the zero itself (same scale)."""
    sign = prepare_sign(img, 64, crop, cv2.INTER_CUBIC)
    gray = cv2.cvtColor(sign, cv2.COLOR_BGR2GRAY)
    ink = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, ANC.CLOSING_KERNEL).astype(np.float32)
    right = ink[12:54, 30:58]
    best = (.28, 42.0, 33.0, 1.0)
    for template in ANC.ZERO_TEMPLATES:
        h, w = template.shape
        sc = cv2.matchTemplate(right, template, cv2.TM_CCOEFF_NORMED)
        yy, xx = np.indices(sc.shape)
        cx, cy = xx + 30 + w // 2, yy + 12 + h // 2
        sc -= .002 * ((cx - 42) ** 2 + (cy - 33) ** 2)
        _, s, _, (x, y) = cv2.minMaxLoc(sc)
        if s > best[0]:
            best = (s, float(cx[y, x]), float(cy[y, x]), h / 27.0)
    match, cx, cy, scale = best

    def window(centre_x):
        M = np.float32([[scale, 0, centre_x - 11.5 * scale], [0, scale, cy - 15.5 * scale]])
        return cv2.warpAffine(ink, M, (24, 32), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)

    left, zero = window(cx - 17 * scale), window(cx)
    norm = max(4.0, np.percentile(zero, 95))            # the zero's own ink strength sets the scale
    return np.clip(left / norm, 0, 1.5), np.clip(zero / norm, 0, 1.5), match


_HOG_W = F._hog((24, 32), cell=4, bins=9)


def selfref_feat(img, crop=0.15):
    """The left digit judged against the sign's OWN zero: both share the photo's blur, lighting
    and resolution. HOG of the left digit (scaled by the zero's ink), HOG of the difference
    left - zero, thumbnails, correlations of the left digit with the zero (whole / right half)."""
    left, zero, match = _windows(img, crop)
    u8 = lambda a: np.uint8(np.clip(a, 0, 1) * 255)
    diff = np.clip(0.5 + 0.5 * (left - zero), 0, 1)

    def ncc(a, b):
        a, b = a - a.mean(), b - b.mean()
        return float((a * b).sum() / (np.sqrt((a * a).sum() * (b * b).sum()) + 1e-6))

    th = lambda a: cv2.resize(a, (12, 16), interpolation=cv2.INTER_AREA).ravel()
    scal = [ncc(left, zero), ncc(left[:, 12:], zero[:, 12:]), ncc(left[:, :12], zero[:, :12]),
            ncc(left[16:], zero[16:]), ncc(left[:16], zero[:16]), match, left.mean(), zero.mean()]
    return np.concatenate([_HOG_W.compute(u8(left)).ravel(), _HOG_W.compute(u8(diff)).ravel(),
                           th(left), th(diff), np.array(scal) * 4]).astype(np.float32)


opinion("selfref", selfref_feat, fit=svm_fit(128),
        about="left digit compared with the sign's own zero (shared blur / light / size)")


def struct_feat(img, crop=0.15):
    """Classic OCR 'zoning + crossings' of the aligned left digit: ink per row and per column,
    3 x 4 zone means, how many ink strokes a line crosses at 6 heights and 4 widths, centroid and
    spread. Coarse on purpose: survives blur and low resolution."""
    left, _, _ = _windows(img, crop)
    a = np.clip(left, 0, 1)
    b = (a > 0.45).astype(np.int8)
    rows_ = a.mean(1)
    cols_ = a.mean(0)
    zones = a.reshape(4, 8, 3, 8).mean((1, 3)).ravel()
    cross_r = [np.count_nonzero(np.diff(b[r]) == 1) for r in (4, 9, 14, 18, 23, 28)]
    cross_c = [np.count_nonzero(np.diff(b[:, c]) == 1) for c in (4, 9, 14, 19)]
    yy, xx = np.mgrid[0:32, 0:24]
    s = a.sum() + 1e-6
    cy, cx = (a * yy).sum() / s, (a * xx).sum() / s
    sy, sx = np.sqrt((a * (yy - cy) ** 2).sum() / s), np.sqrt((a * (xx - cx) ** 2).sum() / s)
    return np.concatenate([rows_, cols_, zones, cross_r, cross_c, [cy / 32, cx / 24, sy / 32, sx / 24, a.mean()]]).astype(np.float32)


opinion("struct", struct_feat, fit=svm_fit(48), about="zoning + stroke crossings of the aligned left digit (OCR-style)")


def lbpleft_feat(img, crop=0.15):
    """LBP texture of the aligned left digit (radius 1, 2 x 2 grid)."""
    left, _, _ = _windows(img, crop)
    g = np.uint8(np.clip(left, 0, 1) * 255)
    return F.lbp_histograms(g, radius=1, grid=2)


opinion("lbpleft", lbpleft_feat, fit=svm_fit(96), about="LBP of the aligned left digit")


# ----------------------------------------------------------------------------- batch 3
class _Bag:
    """Average of several specialist SVMs, each trained on a random 70% of the training SIGNS.
    With only 5-6 Speed 20 signs per fold, one model leans on whichever signs it saw; the bag
    averages that out."""

    def __init__(self, X, rows, labels, ctx, n=5, frac=0.7, k=192):
        rng = np.random.default_rng(0)
        g = ctx["group"][rows]
        tracks = np.unique(g)
        self.models = []
        for _ in range(n):
            # sample per class so every bag keeps both classes
            keep = []
            for c in (0, 1):
                tc = np.unique(g[labels == c])
                keep += list(rng.choice(tc, max(2, int(round(frac * len(tc)))), replace=False))
            r = rows[np.isin(g, keep)]
            self.models.append(LeanSVM(k=k).fit(X, r, ctx["y"][r]))

    def score(self, X, rows):
        return np.mean([m.decision_function(X, rows) for m in self.models], axis=0)


opinion("digit_bag", digit_feat, fit=lambda X, rows, labels, ctx: _Bag(X, rows, labels, ctx),
        score=lambda m, X, rows: m.score(X, rows), about="bag of 5 digit specialists, each on 70% of the signs")


def _dsift():
    return cv2.SIFT_create()


_SIFT = None


def dsift_left_feat(img, crop=0.15):
    """Dense SIFT on the aligned left digit (upsampled x2 to 48 x 64): 2 x 3 grid of 16-px patches."""
    global _SIFT
    if _SIFT is None:
        _SIFT = _dsift()
    left, _, _ = _windows(img, crop)
    g = cv2.resize(np.uint8(np.clip(left, 0, 1) * 255), (48, 64), interpolation=cv2.INTER_LINEAR)
    kps = [cv2.KeyPoint(float(x), float(y), 16) for y in (12, 32, 52) for x in (14, 34)]
    _, d = _SIFT.compute(g, kps)
    d = np.zeros((6, 128), np.float32) if d is None or len(d) != 6 else d
    d = np.sqrt(d / (d.sum(1, keepdims=True) + 1e-6))      # RootSIFT
    return d.ravel().astype(np.float32)


opinion("dsift_left", dsift_left_feat, fit=svm_fit(128), about="dense RootSIFT of the aligned left digit")


def _gabor_bank():
    ks = []
    for lam in (6.0, 10.0):
        for th in np.arange(4) * np.pi / 4:
            k = cv2.getGaborKernel((11, 11), 0.5 * lam, th, lam, 0.6, 0)
            ks.append((k - k.mean()).astype(np.float32))
    return ks


_GABOR = _gabor_bank()


def gabor_left_feat(img, crop=0.15):
    """8 Gabor filters (2 scales x 4 orientations) on the aligned left digit, |response| pooled 4 x 3."""
    left, _, _ = _windows(img, crop)
    a = np.clip(left, 0, 1).astype(np.float32)
    out = []
    for k in _GABOR:
        r = np.abs(cv2.filter2D(a, cv2.CV_32F, k))
        out.append(r.reshape(4, 8, 3, 8).mean((1, 3)).ravel())
    return np.concatenate(out).astype(np.float32)


opinion("gabor_left", gabor_left_feat, fit=svm_fit(64), about="Gabor bank on the aligned left digit")


def leftmc_feat(img, crop=0.15):
    """Left-digit HOG + band thumbnail at three crops (crop-0.03, crop, crop+0.03): scale variety in one vector."""
    S = 64
    out = []
    for c in (crop - 0.03, crop, crop + 0.03):
        sign = prepare_sign(img, S, c, cv2.INTER_CUBIC)
        gray = cv2.cvtColor(sign, cv2.COLOR_BGR2GRAY)
        band = F._unit(cv2.equalizeHist(gray[int(.2 * S):int(.8 * S), int(.08 * S):int(.92 * S)]))
        left = band[:, :band.shape[1] // 2 + 2]
        out.append(F._HOG_DIGIT.compute(F._u8(cv2.resize(left, (32, 40)))).ravel())
        out.append(cv2.resize(band, (24, 14), interpolation=cv2.INTER_AREA).ravel())
    return np.concatenate(out).astype(np.float32)


opinion("leftmc", leftmc_feat, about="left digit at three crops in one vector")


# ----------------------------------------------------------------------------- 30 vs trucks (second referee)
# Stage 1's own mistakes are mostly Speed 30 <-> No trucks on tiny, glared photos. Same idea as the
# 20/30 referee: specialists trained on classes 1 and 2 only (score positive = No trucks).
opinion("digit12", digit_feat, labels=(1, 2), about="digit/centre specialist, Speed 30 vs No trucks")
opinion("selfref12", selfref_feat, fit=svm_fit(128), labels=(1, 2),
        about="zero-aligned windows + zero match score, Speed 30 vs No trucks")
