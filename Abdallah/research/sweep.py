"""
sweep.py — wide search over pipeline variations, one factor at a time.

    python -m research.sweep --data "<Training Set>" --stage features1 --tag run1   (from Abdallah/)
    (stages: features1, model1, augment, features2, features1b, features2b,
     and round 3: clean3, features3, families3, model3, features2c, augment3, augment2c)

Protocol (identical for every variant, so they are comparable):
  * 5-fold StratifiedGroupKFold grouped by track, same folds for every variant
    (seed 0 for screening; finalists are re-checked with 3 shuffles in
    evaluate.py through the full two-stage cascade).
  * training folds get the augmented pool chosen by the variant (default:
    Speed-20 jitter x10 + 1 defect copy per image). Validation images are never
    augmented. Multi-crop copies are left out of screening for speed.
  * every classifier sees the same input: StandardScaler -> PCA(192) -> model,
    unless the variant itself changes that.
  * score = pooled out-of-fold weighted F1 + the same on a stress copy (each
    validation image with one random synthetic defect, fixed per image).
  * features1 / model1 / augment: stage 1 only (5 classes).
    features2: Speed 20 vs 30 specialist only, scored on true 0/1 images.
Results go to research/results/sweep_<stage>_<tag>.json (never silently resumed).
"""

import argparse
import json
import threading
import time

import cv2
import numpy as np
from joblib import Parallel, delayed
from sklearn.decomposition import PCA
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, Normalizer, StandardScaler
from sklearn.svm import SVC

from pipeline import augment as A
from pipeline.data import load_training_set
from pipeline.images import crop_border, to_bgr
from research import evaluate as E
from research import methods as M
from research.variants import symbol

FOLD_JOBS = 3                       # concurrent folds (memory)

# ============================================================================ stage-1 feature builder
_TLS = threading.local()


def _hog(win, cell, bins, signed=False):
    """One HOGDescriptor per (thread, config): avoids sharing OpenCV objects across threads."""
    cache = getattr(_TLS, "hogs", None)
    if cache is None:
        cache = _TLS.hogs = {}
    key = (win, cell, bins, signed)
    if key not in cache:
        cache[key] = cv2.HOGDescriptor(win, (2 * cell, 2 * cell), (cell, cell), (cell, cell),
                                       bins, 1, -1.0, 0, 0.2, False, 64, signed)
    return cache[key]


def _chroma(sign, name):
    f = sign.astype(np.float32)
    b, g, r = f[..., 0], f[..., 1], f[..., 2]
    s = b + g + r + 1.0
    v = {"red": (r - np.maximum(g, b)), "blue": (b - np.maximum(r, g))}[name] / s * 3
    return (np.clip(v, 0, 1) * 255).astype(np.uint8)


def _channel(sign, gray, name):
    if name == "gray":
        return gray
    if name in ("red", "blue"):
        return _chroma(sign, name)
    if name.startswith("lab_"):
        return cv2.cvtColor(sign, cv2.COLOR_BGR2LAB)[..., {"lab_l": 0, "lab_a": 1, "lab_b": 2}[name]]
    if name.startswith("ycc_"):
        return cv2.cvtColor(sign, cv2.COLOR_BGR2YCrCb)[..., {"ycc_cr": 1, "ycc_cb": 2}[name]]
    if name == "hsv_s":
        return cv2.cvtColor(sign, cv2.COLOR_BGR2HSV)[..., 1]
    if name == "blackhat":
        return M.blackhat(gray)
    if name == "redclose":
        return M.red_closed(sign)
    raise ValueError(name)


def _make_lbp_lut():
    lut = np.full(256, 58, np.uint8); k = 0
    for v in range(256):
        bits = [(v >> i) & 1 for i in range(8)]
        if sum(bits[i] != bits[(i + 1) % 8] for i in range(8)) <= 2:
            lut[v] = k; k += 1
    return lut


_LBP_LUT = _make_lbp_lut()                       # built once at import: no thread race


def _lbp_hist(gray, radius=1, grid=4):
    """Uniform LBP (8 neighbours at `radius`) histograms on a grid x grid layout (59 bins each)."""
    r = radius
    g = gray.astype(np.int16)
    c = g[r:-r, r:-r]
    H, W = g.shape
    offs = [(-r, -r), (-r, 0), (-r, r), (0, r), (r, r), (r, 0), (r, -r), (0, -r)]
    code = np.zeros_like(c, dtype=np.uint8)
    for i, (dy, dx) in enumerate(offs):
        n = g[r + dy:H - r + dy, r + dx:W - r + dx]
        code |= ((n >= c).astype(np.uint8) << i)
    u = _LBP_LUT[code]
    h, w = u.shape
    out = []
    for gy in range(grid):
        for gx in range(grid):
            cell = u[gy * h // grid:(gy + 1) * h // grid, gx * w // grid:(gx + 1) * w // grid]
            hist = np.bincount(cell.ravel(), minlength=59).astype(np.float32)
            out.append(hist / max(hist.sum(), 1))
    return np.concatenate(out)


def _ink_projection(gray):
    """Otsu 'ink' mask of the central 70% -> 16 row means + 16 column means."""
    h, w = gray.shape
    c = gray[int(.15 * h):int(.85 * h), int(.15 * w):int(.85 * w)]
    _, m = cv2.threshold(c, 0, 1, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    m = cv2.resize(m.astype(np.float32), (16, 16), interpolation=cv2.INTER_AREA)
    return np.concatenate([m.mean(1), m.mean(0)])


BASE1 = dict(crop=0.15, size=48, denoise="none", contrast="eq", channels=("gray", "red"),
             cell=8, bins=9, signed=False, extras=(), extra_weight=1.0,
             locate="fixed", clean="none", gray_clean="none", blocks=())     # round-3 options (methods.py)


def build(p):
    """Return feature function img -> vector for parameter dict p (overrides BASE1)."""
    p = dict(BASE1, **p)

    def fn(img, crop=None):
        cr = p["crop"] if crop is None else crop
        bgr = to_bgr(img)
        sign = M.hough_crop(bgr, cr) if p["locate"] == "hough" else crop_border(bgr, cr)
        if p["clean"] != "none":
            sign = M.CLEAN[p["clean"]](sign)
        S = p["size"]
        sign = cv2.resize(sign, (S, S), interpolation=cv2.INTER_AREA)
        if p["denoise"] == "median":
            sign = cv2.medianBlur(sign, 3)
        elif p["denoise"] == "bilateral":
            sign = cv2.bilateralFilter(sign, 5, 40, 5)
        elif p["denoise"] == "gauss":
            sign = cv2.GaussianBlur(sign, (3, 3), 0.8)
        gray = cv2.cvtColor(sign, cv2.COLOR_BGR2GRAY)
        if p["gray_clean"] != "none":
            gray = M.GRAY_CLEAN[p["gray_clean"]](gray)
        ct = p["contrast"]
        if ct == "eq":
            gray = cv2.equalizeHist(gray)
        elif ct.startswith("clahe"):                 # e.g. "clahe2x4" = clip 2, 4x4 tiles
            clip, tiles = ct[5:].split("x")
            gray = cv2.createCLAHE(float(clip), (int(tiles), int(tiles))).apply(gray)   # per call: thread-safe
        elif ct == "stretch":                        # 2-98 percentile stretch
            lo, hi = np.percentile(gray, (2, 98))
            gray = np.clip((gray.astype(np.float32) - lo) * 255.0 / max(hi - lo, 1), 0, 255).astype(np.uint8)
        elif ct.startswith("gamma"):                 # e.g. "gamma0.7", no equalisation
            gam = float(ct[5:])
            gray = cv2.LUT(gray, np.clip(255 * (np.arange(256) / 255.0) ** gam, 0, 255).astype(np.uint8))
        elif ct != "none":
            raise ValueError(ct)
        parts = []
        for ch in p["channels"]:                     # "red:s18" -> signed 18-bin HOG on that channel
            name, _, opt = ch.partition(":")
            bins, signed = (int(opt[1:]), True) if opt.startswith("s") else (p["bins"], p["signed"])
            parts.append(_hog((S, S), p["cell"], bins, signed).compute(_channel(sign, gray, name)).ravel())
        extra = []
        for ex in p["extras"]:
            if ex.startswith("lbp"):                 # "lbp_r1_g4", "lbp_r2_g4_sqrt"
                bits = ex.split("_")
                h = _lbp_hist(gray, int(bits[1][1:]), int(bits[2][1:]))
                extra.append(np.sqrt(h) if "sqrt" in bits else h)
            elif ex == "colorhist2x2":               # spatial HSV hist, 2x2 cells, 12x4 bins
                hsv = cv2.cvtColor(sign, cv2.COLOR_BGR2HSV)
                for gy in range(2):
                    for gx in range(2):
                        cell = hsv[gy * S // 2:(gy + 1) * S // 2, gx * S // 2:(gx + 1) * S // 2]
                        hh = cv2.calcHist([cell], [0, 1], None, [12, 4], [0, 180, 0, 256]).ravel()
                        extra.append(hh / max(hh.sum(), 1))
            elif ex == "ink":
                extra.append(_ink_projection(gray))
            elif ex == "thumb":
                extra.append(cv2.resize(gray, (12, 12), interpolation=cv2.INTER_AREA).ravel() / 255.0)
            else:
                raise ValueError(ex)
        if extra:          # L2-normalised block; its weight is applied AFTER scaling (see make_model)
            e = np.concatenate(extra)
            parts.append(e / (np.linalg.norm(e) + 1e-6) * np.sqrt(len(e)))
        for b in p["blocks"]:                        # round-3 blocks, each normalised on its own
            fb, norm = M.BLOCKS[b]
            v = fb(sign, gray)
            parts.append(v / (np.linalg.norm(v) + 1e-6) * np.sqrt(len(v)) if norm else v)
        return np.concatenate(parts).astype(np.float32)
    return fn


# ============================================================================ stage-2 feature builder
BASE2 = dict(crop=0.15, zoom=64, band=(.2, .8, .08, .92), part="left", cells=(4,), bins=9,
             thumb=(24, 14), contrast="minmax", interp="cubic", symbol=False, extras2=(), whole=None)


def build2(p):
    p = dict(BASE2, **p)

    def fn(img, crop=None):
        cr = p["crop"] if crop is None else crop
        S = p["zoom"]
        interp = cv2.INTER_CUBIC if p["interp"] == "cubic" else cv2.INTER_AREA
        sign = cv2.resize(crop_border(to_bgr(img), cr), (S, S), interpolation=interp)
        gray = cv2.cvtColor(sign, cv2.COLOR_BGR2GRAY)
        y0, y1, x0, x1 = p["band"]
        band = gray[int(y0 * S):int(y1 * S), int(x0 * S):int(x1 * S)]
        if p["contrast"] == "eq":
            band = cv2.equalizeHist(band)
        elif p["contrast"] == "clahe":
            band = cv2.createCLAHE(2.0, (2, 2)).apply(band)
        band = cv2.normalize(band.astype(np.float32), None, 0, 1, cv2.NORM_MINMAX)
        if p["part"] == "left":
            region, win = band[:, :band.shape[1] // 2 + 2], (32, 40)       # fixed window
        else:
            region, win = band, (64, 40)
        img8 = (cv2.resize(region, win) * 255).astype(np.uint8)
        parts = [_hog(win, c, p["bins"]).compute(img8).ravel() for c in p["cells"]]
        if p["thumb"]:
            parts.append(cv2.resize(band, p["thumb"], interpolation=cv2.INTER_AREA).ravel())
        if p["symbol"]:
            parts.append(symbol(img, cr))
        if p["extras2"]:                             # round 3: LBP / zoning / Gabor / Hu of the digit
            parts.append(M.digit_extras(band, band[:, :band.shape[1] // 2 + 2], p["extras2"]))
        if p["whole"]:                               # round 3: whole-sign stage-1 style features too
            parts.append(whole(img, crop))
        return np.concatenate(parts).astype(np.float32)

    whole = build(p["whole"]) if p["whole"] else None
    return fn


# ============================================================================ models
def class_weights(y_orig, mode, w0=1.0):
    """Class weights from ORIGINAL training-fold counts (not inflated by augmentation)."""
    if mode == "none":
        return None
    if mode == "balanced":                        # sklearn's rule on whatever rows are passed
        return "balanced"
    cls, n = np.unique(y_orig, return_counts=True)
    w = len(y_orig) / (len(cls) * n)
    if mode == "sqrt_orig":
        w = np.sqrt(w)
    d = {int(c): float(v) for c, v in zip(cls, w)}
    if 0 in d:
        d[0] *= w0
    return d


def make_model(m, n_feat, cw):
    pre = [StandardScaler()] if m.get("scale", True) else []
    if m.get("l2"):
        pre = [Normalizer()] + pre
    if m.get("sqrt"):                                # Hellinger map of histogram features
        pre = [FunctionTransformer(M.hellinger)] + pre
    if m.get("bovw"):                                # dense SIFT -> visual-word histograms (fit per fold)
        pre = [M.BoVW(m["bovw"])] + pre
    if m.get("extra_weight", 1.0) != 1.0 or m.get("col_weights"):   # weights applied AFTER scaling
        w = np.ones(n_feat, np.float32)
        if m.get("extra_weight", 1.0) != 1.0:
            w[n_feat - m["extra_cols"]:] = m["extra_weight"]
        for a, b, wt in m.get("col_weights", ()):    # e.g. red HOG block = columns 900..1800
            w[a:b] = wt
        pre.append(FunctionTransformer(lambda Z, w=w: Z * w))
    k = m.get("pca", 192)
    reduced = bool(k) and n_feat > k
    if reduced:
        pre.append(PCA(k, whiten=m.get("whiten", False), svd_solver="randomized", random_state=0))
    name = m.get("clf", "svm_rbf")
    C = m.get("C", 10)
    if name == "svm_rbf":
        mult = m.get("gamma_mult", 1.0)              # gamma = mult x sklearn's "scale" value
        est = SVC(C=C, gamma="scale" if mult == 1.0 else _GammaMult(mult), class_weight=cw)
    elif name == "svm_poly2":
        est = SVC(C=C, kernel="poly", degree=2, coef0=1, gamma="scale", class_weight=cw)
    elif name == "logreg":
        est = LogisticRegression(C=0.1, class_weight=cw, max_iter=5000)
    elif name == "knn5":
        est = KNeighborsClassifier(5, weights="distance")
    elif name == "extra_trees":
        est = ExtraTreesClassifier(500, class_weight=cw, n_jobs=2, random_state=0)
    elif name == "hist_gboost":
        est = HistGradientBoostingClassifier(max_iter=300, class_weight=cw, random_state=0)
    elif name in M.CLASSIFIERS:
        est = M.make_classifier(name, C, cw, m)
    else:
        raise ValueError(name)
    return make_pipeline(*pre, est)


class _GammaMult(float):
    """Marker; replaced below by a concrete gamma once the training data is known."""


def _fit_with_gamma(model, X, y):
    """SVC gamma = multiplier x sklearn's 'scale' value computed on the transformed training data."""
    est = model.steps[-1][1]
    if isinstance(getattr(est, "gamma", None), _GammaMult):
        mult = float(est.gamma)
        Xt = X
        for _, step in model.steps[:-1]:
            Xt = step.fit_transform(Xt, y)
        var = Xt.var()
        est.set_params(gamma=mult / (Xt.shape[1] * var) if var > 0 else mult)
        est.fit(Xt, y)
        return model
    return model.fit(X, y)


# ============================================================================ screening harness
def mild_jitter(img, rng):
    h, w = img.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2, h / 2), rng.uniform(-4, 4), rng.uniform(0.96, 1.04))
    M[0, 2] += rng.uniform(-1, 1) * 0.02 * w
    M[1, 2] += rng.uniform(-1, 1) * 0.02 * h
    out = cv2.warpAffine(img, M, (w, h), borderMode=cv2.BORDER_REFLECT)
    return A.gamma(out, rng.uniform(0.8, 1.2))


class Ctx:
    def __init__(self, data):
        self.images, self.y, self.g, _ = load_training_set(data)
        y = self.y
        rng = np.random.default_rng(0)
        pool, src, kind, rank = [], [], [], []
        for i, (im, lab) in enumerate(zip(self.images, y)):
            if lab == 0:
                for j in range(10):
                    pool.append(A.jitter(im, rng)); src.append(i); kind.append("rare"); rank.append(j)
                for j in range(10):
                    pool.append(mild_jitter(im, rng)); src.append(i); kind.append("rare_mild"); rank.append(j)
            for j in range(2):
                base = A.jitter(im, rng) if lab == 0 else im
                pool.append(A.corrupt(base, rng)); src.append(i); kind.append("defect"); rank.append(j)
            pool.append(mild_jitter(im, rng)); src.append(i); kind.append("all_mild"); rank.append(0)
        # round 3: digit transplants (own rng, appended last, so the pool above is unchanged).
        # src = the image whose digit (and label) is used, src2 = the host sign; a transplant
        # is used only when BOTH come from training-fold tracks.
        src2 = [-1] * len(pool)
        rng = np.random.default_rng(7)
        i20, i30 = np.flatnonzero(y == 0), np.flatnonzero(y == 1)
        for i in i20:
            for j in range(10):                      # this sign's "2" pasted into a Speed 30 sign
                h = int(rng.choice(i30))
                pool.append(M.transplant(self.images[h], self.images[i])); src.append(i); src2.append(h)
                kind.append("tp20"); rank.append(j)
            for j in range(10):                      # a Speed 30 "3" pasted into this Speed 20 sign
                d = int(rng.choice(i30))
                pool.append(M.transplant(self.images[i], self.images[d])); src.append(d); src2.append(i)
                kind.append("tp30"); rank.append(j)
        self.src2 = np.array(src2)
        self.pool, self.src, self.kind, self.rank = pool, np.array(src), np.array(kind), np.array(rank)
        rng = np.random.default_rng(123)
        names = list(A.DEFECTS)
        sk = np.array([names[i % len(names)] for i in range(len(y))]); rng.shuffle(sk)
        self.stress = [A.corrupt(im, rng, k) for im, k in zip(self.images, sk)]
        self.stress_kind = sk

    def pool_mask(self, aug):
        a = dict(dict(rare=10, rare_kind="rare", defect=1, all_mild=0, tp20=0, tp30=0), **aug)
        return (((self.kind == a["rare_kind"]) & (self.rank < a["rare"])) |
                ((self.kind == "defect") & (self.rank < a["defect"])) |
                ((self.kind == "all_mild") & (self.rank < a["all_mild"])) |
                ((self.kind == "tp20") & (self.rank < a["tp20"])) |
                ((self.kind == "tp30") & (self.rank < a["tp30"])))


def screen(ctx, fn, model=None, aug=None, classes=None, seed=0):
    model, aug = model or {}, aug or {}
    y, g, src = ctx.y, ctx.g, ctx.src
    keep = np.isin(y, classes) if classes is not None else np.ones(len(y), bool)
    pool_idx = np.flatnonzero(ctx.pool_mask(aug) & keep[src])
    X = E.feats(ctx.images, fn)
    XA = E.feats([ctx.pool[i] for i in pool_idx], fn)
    XS = E.feats(ctx.stress, fn)
    psrc, psrc2 = src[pool_idx], ctx.src2[pool_idx]
    idx = np.flatnonzero(keep)
    cv = StratifiedGroupKFold(5, shuffle=True, random_state=seed)

    def fold(tr, te):
        tr, te = idx[tr], idx[te]
        sel = np.isin(psrc, tr) & ((psrc2 < 0) | np.isin(psrc2, tr))
        cw = class_weights(y[tr], model.get("cw", "balanced"), model.get("w0", 1.0))
        clf = _fit_with_gamma(make_model(model, X.shape[1], cw), np.vstack([X[tr], XA[sel]]),
                              np.concatenate([y[tr], y[psrc[sel]]]))
        return te, clf.predict(X[te]), clf.predict(XS[te])

    pred, sp = np.full(len(y), -1), np.full(len(y), -1)
    for te, p, s in Parallel(n_jobs=FOLD_JOBS, backend="threading")(
            delayed(fold)(tr, te) for tr, te in cv.split(idx, y[idx], g[idx])):
        pred[te], sp[te] = p, s
    yy, pp, ss, sk = y[idx], pred[idx], sp[idx], ctx.stress_kind[idx]
    return {"wF1": float(f1_score(yy, pp, average="weighted")), "errors": int((yy != pp).sum()),
            "stress_wF1": float(f1_score(yy, ss, average="weighted")), "dims": int(X.shape[1]),
            "stress_acc": {k: float(np.mean(ss[sk == k] == yy[sk == k])) for k in A.DEFECTS},
            "20->30": int(((yy == 0) & (pp == 1)).sum()), "30->20": int(((yy == 1) & (pp == 0)).sum()),
            "30->2": int(((yy == 1) & (pp == 2)).sum()),
            "pred": pp.tolist()}


# ============================================================================ variant lists
def features1_variants():
    V = {"base": {}}
    for c in (0.10, 0.12, 0.18, 0.20):
        V[f"crop {c}"] = dict(crop=c)
    for s, c in ((32, 4), (40, 5), (56, 8), (64, 8)):   # (64,16) crashes OpenCV when multi-threaded
        V[f"size {s} cell {c}"] = dict(size=s, cell=c)
    for ct in ("none", "clahe2x4", "clahe2x2", "clahe2x8", "stretch", "gamma0.7", "gamma1.4"):
        V[f"contrast {ct}"] = dict(contrast=ct)
    for dn in ("median", "bilateral", "gauss"):
        V[f"denoise {dn}"] = dict(denoise=dn)
    for cell, bins in ((6, 9), (4, 9), (8, 12), (8, 18)):
        V[f"hog cell {cell} bins {bins}"] = dict(cell=cell, bins=bins)
    V["hog signed 18 bins"] = dict(bins=18, signed=True)
    for chs in (("gray",), ("gray", "red", "blue"), ("gray", "lab_a"), ("gray", "lab_a", "lab_b"),
                ("gray", "red", "lab_a", "lab_b"), ("gray", "ycc_cr", "ycc_cb"), ("gray", "red", "hsv_s")):
        V["channels " + "+".join(chs)] = dict(channels=chs)
    for ex in ("lbp_r1_g4", "lbp_r2_g4", "lbp_r1_g2", "colorhist2x2", "ink", "thumb"):
        for wgt in (0.5, 1.0):
            V[f"extra {ex} w{wgt}"] = dict(extras=(ex,), extra_weight=wgt)
    return V


def model1_variants():
    V = {"base svm_rbf C10 pca192": {}}
    for k in (96, 384, 0):
        V[f"pca {k or 'none'}"] = dict(pca=k)
    V["pca192 whiten"] = dict(whiten=True)
    V["no scaler"] = dict(scale=False)
    V["l2 normalise rows"] = dict(l2=True)
    for C in (3, 30):
        for gm in (0.5, 1.0, 2.0):
            V[f"C{C} gamma x{gm}"] = dict(C=C, gamma_mult=gm)
    for gm in (0.5, 2.0):
        V[f"C10 gamma x{gm}"] = dict(gamma_mult=gm)
    for cw in ("none", "balanced_orig", "sqrt_orig"):
        V[f"class weight {cw}"] = dict(cw=cw)
    for w0 in (0.5, 2.0):
        V[f"balanced_orig Speed20 weight x{w0}"] = dict(cw="balanced_orig", w0=w0)
    for C in (1, 10):
        V[f"poly2 C{C}"] = dict(clf="svm_poly2", C=C)
    for clf in ("logreg", "knn5", "extra_trees", "hist_gboost"):
        V[clf] = dict(clf=clf)
    return V


def augment_variants():
    V = {"base rare10 defect1": {}}
    for r in (0, 3, 5):
        V[f"rare {r}"] = dict(rare=r)
    V["rare 10 mild jitter"] = dict(rare_kind="rare_mild")
    for d in (0, 2):
        V[f"defect {d}"] = dict(defect=d)
    V["+1 mild jitter copy all classes"] = dict(all_mild=1)
    return V


def features2_variants():
    V = {"base": {}}
    V["+ symbol features"] = dict(symbol=True)
    for z in (48, 80):
        V[f"zoom {z}"] = dict(zoom=z)
    V["whole band"] = dict(part="whole")
    V["cells 8"] = dict(cells=(8,))
    V["cells 4+8"] = dict(cells=(4, 8))
    V["bins 12"] = dict(bins=12)
    V["no thumbnail"] = dict(thumb=None)
    V["thumb 32x18"] = dict(thumb=(32, 18))
    V["band tighter"] = dict(band=(.25, .75, .12, .88))
    V["band looser"] = dict(band=(.15, .85, .05, .95))
    V["band equalised"] = dict(contrast="eq")
    V["band clahe 2x2"] = dict(contrast="clahe")
    V["area interp"] = dict(interp="area")
    for c in (0.12, 0.18):
        V[f"crop {c}"] = dict(crop=c)
    return V


def features2_combos():
    """Round 2: combine the round-1 specialist winners (band equalised, + symbol, cells 8, zoom 80)."""
    eq = dict(contrast="eq")
    return {
        "eq (round-1 winner)":       eq,
        "eq + symbol":               dict(eq, symbol=True),
        "eq + cells 8":              dict(eq, cells=(8,)),
        "eq + zoom 80":              dict(eq, zoom=80),
        "eq + cells 8 + symbol":     dict(eq, cells=(8,), symbol=True),
        "eq + zoom 80 + symbol":     dict(eq, zoom=80, symbol=True),
        "eq + whole band":           dict(eq, part="whole"),
        "eq + whole band + cells 8": dict(eq, part="whole", cells=(8,)),
    }


LBP2 = dict(extras=("lbp_r2_g4",))                  # round-1 stage-1 winner = new base


def features1b_variants():
    """Round 2 (Codex astra suggestions), all on top of HOG gray+red + LBP r2."""
    V = {"base2 (gray+red+lbp r2)": (LBP2, {})}
    V["gray u9 + red s18"] = (dict(LBP2, channels=("gray", "red:s18")), {})
    V["gray s18 + red u9"] = (dict(LBP2, channels=("gray:s18", "red")), {})
    V["gray s18 + red s18"] = (dict(LBP2, channels=("gray:s18", "red:s18")), {})
    for ex in ("lbp_r3_g4", "lbp_r2_g3", "lbp_r2_g6", "lbp_r2_g4_sqrt"):
        V[ex] = (dict(extras=(ex,)), {})
    for wt in (0.75, 1.5):
        V[f"lbp weight {wt}"] = (LBP2, {"extra_weight": wt, "extra_cols": 944})
    for wt in (0.5, 2.0):
        V[f"red HOG weight {wt}"] = (LBP2, {"col_weights": [(900, 1800, wt)]})
    V["crop 0.18"] = (dict(LBP2, crop=0.18), {})
    V["C3"] = (LBP2, {"C": 3})
    return V


# ============================================================================ round 3 (methods.py)
P3B = dict(channels=("gray:s18", "red:s18"), extras=("lbp_r2_g4",))   # final stage-1 features (= pipeline.features.stage1_features)
D2 = dict(contrast="eq", cells=(8,), symbol=True)                      # final digit features (= pipeline.features.digit_features)


def clean3_variants():
    """Image clean-up and localisation in front of the final stage-1 features."""
    V = {"P3 base": P3B}
    for c in ("grayworld", "retinex_color", "inpaint_glare", "unsharp", "nlmeans"):
        V[f"clean {c}"] = dict(P3B, clean=c)
    for c in ("retinex", "wiener"):
        V[f"gray clean {c}"] = dict(P3B, gray_clean=c)
    V["hough circle crop"] = dict(P3B, locate="hough")
    return V


N_P3 = 4544                                                            # length of the P3 stage-1 vector


def features3_variants():
    """One new feature family added to the final stage-1 features. A small block next to 4,544
    HOG/LBP numbers barely moves PCA, so small blocks are also tried at "equal share": after
    scaling, the block is up-weighted to the total variance of one HOG channel (1,800 numbers)."""
    V = {"P3 base": (P3B, {})}
    for b in ("gabor", "glcm", "dct", "dsift", "hu_shape", "canny"):
        V[f"+ {b}"] = (dict(P3B, blocks=(b,)), {})
    for b, n in (("gabor", 128), ("glcm", 240), ("dct", 100), ("hu_shape", 36), ("canny", 36)):
        V[f"+ {b} (equal share)"] = (dict(P3B, blocks=(b,)),
                                     {"col_weights": [(N_P3, N_P3 + n, float(np.sqrt(1800 / n)))]})
    V["+ blackhat HOG"] = (dict(P3B, channels=P3B["channels"] + ("blackhat:s18",)), {})
    V["red HOG on closed redness"] = (dict(P3B, channels=("gray:s18", "redclose:s18")), {})
    return V


def families3_variants():
    """Each feature family ALONE, same scaler -> PCA 192 -> RBF SVM: which cue carries the signal."""
    none = dict(channels=())
    return {
        "HOG gray (signed)":      (dict(channels=("gray:s18",)), {}),
        "HOG redness (signed)":   (dict(channels=("red:s18",)), {}),
        "HOG gray + redness":     (dict(channels=("gray:s18", "red:s18")), {}),
        "LBP":                    (dict(none, extras=("lbp_r2_g4",)), {}),
        "Gabor":                  (dict(none, blocks=("gabor",)), {}),
        "GLCM (Haralick)":        (dict(none, blocks=("glcm",)), {}),
        "DCT":                    (dict(none, blocks=("dct",)), {}),
        "dense SIFT grid":        (dict(none, blocks=("dsift",)), {}),
        "bag of words (SIFT)":    (dict(none, blocks=("dsift_desc",)), {"bovw": 100, "pca": 0}),
        "Hu moments + shape":     (dict(none, blocks=("hu_shape",)), {}),
        "Canny edge density":     (dict(none, blocks=("canny",)), {}),
        "colour histogram":       (dict(none, extras=("colorhist2x2",)), {}),
        "raw pixels 16x16 RGB":   (dict(none, blocks=("thumb_rgb",)), {}),
    }


def model3_variants():
    """Other classical classifiers on the final stage-1 features (same scaled + PCA input)."""
    V = {"P3 base svm_rbf": {}}
    for c in ("lda", "lda_knn", "qda", "gnb", "rf", "adaboost", "nearest_centroid", "ridge",
              "svm_ovr", "vote3"):
        V[c] = dict(clf=c)
    V["rf on raw features (no PCA)"] = dict(clf="rf", pca=0)          # trees prefer unrotated features
    V["hellinger + svm_rbf"] = dict(sqrt=True)                       # sqrt, then standardised
    V["sqrt without scaler (true Hellinger map)"] = dict(sqrt=True, scale=False)   # Codex review
    V["expert fusion (SVM per block)"] = dict(clf="fusion", scale=False, pca=0)
    return V


def features2c_variants():
    """Speed 20 vs 30 specialist: extra digit features and other classifiers on digit_v2."""
    V = {"digit_v2 base": (D2, {})}
    for ex in ("lbp", "zoning", "gabor", "hu"):
        V[f"+ {ex}"] = (dict(D2, extras2=(ex,)), {})
    for ex, n in (("lbp", 236), ("zoning", 68), ("gabor", 32), ("hu", 12)):   # weight = left-digit HOG (432)
        V[f"+ {ex} (equal share)"] = (dict(D2, extras2=(ex,)),
                                      {"col_weights": [(4260, 4260 + n, float(np.sqrt(432 / n)))]})
    for c in ("lda", "rf", "logreg", "knn5", "adaboost", "svm_poly2", "gnb"):
        V[f"clf {c}"] = (D2, dict(clf=c))
    return V


def features2d_variants():
    """Speed 20 vs 30 specialist that also sees whole-sign features (stage-1 style)."""
    return {
        "digit_v2 base":                     D2,
        "+ P3 stage-1 features":             dict(D2, whole=P3B),
        "+ black-hat HOG of the sign":       dict(D2, whole=dict(channels=("blackhat:s18",))),
        "+ Gabor of the sign":               dict(D2, whole=dict(channels=(), blocks=("gabor",))),
        "+ gray HOG of the sign (signed)":   dict(D2, whole=dict(channels=("gray:s18",))),
    }


def augment3_variants():
    """Digit transplant (methods.transplant) vs plain jitter for the rare Speed 20 class."""
    return {
        "base: jitter x10":                 {},
        "+ transplant 2->30 x5":            dict(tp20=5),
        "+ transplant 2->30 x10":           dict(tp20=10),
        "+ transplant both ways x10":       dict(tp20=10, tp30=10),
        "transplant x10 instead of jitter": dict(rare=0, tp20=10),
    }


EXTRA_DIMS = {"lbp_r1_g4": 944, "lbp_r2_g4": 944, "lbp_r1_g2": 236, "colorhist2x2": 192, "ink": 32, "thumb": 144}


def _extra_model(v):
    if v.get("extra_weight", 1.0) == 1.0:
        return {}
    return {"extra_weight": v["extra_weight"], "extra_cols": sum(EXTRA_DIMS[e] for e in v["extras"])}


STAGES = {
    "features1": lambda: [(k, build(v), _extra_model(v), {}, None) for k, v in features1_variants().items()],
    "model1":    lambda: [(k, build({}), v, {}, None) for k, v in model1_variants().items()],
    "augment":   lambda: [(k, build({}), {}, v, None) for k, v in augment_variants().items()],
    "features2": lambda: [(k, build2(v), {}, {}, (0, 1)) for k, v in features2_variants().items()],
    "features1b": lambda: [(k, build(f), m, {}, None) for k, (f, m) in features1b_variants().items()],
    "features2b": lambda: [(k, build2(v), {}, {}, (0, 1)) for k, v in features2_combos().items()],
    "clean3":    lambda: [(k, build(v), {}, {}, None) for k, v in clean3_variants().items()],
    "features3": lambda: [(k, build(f), m, {}, None) for k, (f, m) in features3_variants().items()],
    "families3": lambda: [(k, build(f), m, {}, None) for k, (f, m) in families3_variants().items()],
    "model3":    lambda: [(k, build(P3B), v, {}, None) for k, v in model3_variants().items()],
    "features2c": lambda: [(k, build2(f), m, {}, (0, 1)) for k, (f, m) in features2c_variants().items()],
    "features2d": lambda: [(k, build2(v), {}, {}, (0, 1)) for k, v in features2d_variants().items()],
    "augment3":  lambda: [(k, build(P3B), {}, v, None) for k, v in augment3_variants().items()],
    "augment2c": lambda: [(k, build2(D2), {}, v, (0, 1)) for k, v in augment3_variants().items()],
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--stage", required=True, choices=list(STAGES))
    ap.add_argument("--tag", required=True, help="name of this run; output file must not exist")
    ap.add_argument("--only", default=None, help="comma list of variant names")
    args = ap.parse_args()
    out_path = E.HERE / "results" / f"sweep_{args.stage}_{args.tag}.json"
    assert not out_path.exists(), f"{out_path} exists; pick a new --tag"
    t0 = time.time()
    ctx = Ctx(args.data)
    print(f"context ready ({time.time()-t0:.0f}s)", flush=True)
    jobs = STAGES[args.stage]()
    if args.only:
        jobs = [j for j in jobs if j[0] in args.only.split(",")]
    res = {"_meta": {"stage": args.stage, "n_images": int(len(ctx.y)), "BASE1": BASE1, "BASE2": BASE2,
                     "protocol": "5-fold StratifiedGroupKFold seed 0, pooled OOF weighted F1"}}
    for name, fn, model, aug, classes in jobs:
        r = screen(ctx, fn, model, aug, classes)
        res[name] = r
        out_path.write_text(json.dumps(res, indent=1, default=str))
        print(f"{name:36s} wF1 {r['wF1']:.4f} err {r['errors']:4d} 20->30 {r['20->30']:3d} "
              f"30->20 {r['30->20']:3d} 30->2 {r['30->2']:3d} stress {r['stress_wF1']:.4f} "
              f"dims {r['dims']}  ({time.time()-t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
