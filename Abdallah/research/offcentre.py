"""
offcentre.py — IDEA 1 (Docs/ideas.txt): off-centre signs. Measure the problem, then try to fix it.

Uses EXACTLY today's split from train.py (seed 42): 47 signs (1,410 photos) locked as test,
5 grouped folds (StratifiedGroupKFold(5, shuffle=True, random_state=42)) over the other 185
signs (5,550 photos). The split is re-derived and checked against
research/results/train_holdout_cv.json before anything runs.

Test copies (every photo, fixed seeds; never used for training):
    normal        unchanged
    mild_window   no artificial fill: a sub-window covering 80-88% of the width and height,
                  at one of 8 corner/edge positions, resized back to the original size
    mild_fill     whole photo scaled 0.9-1.1 and shifted 5-10% of the frame in a random direction
    extreme       whole photo shrunk to 50-70% of the frame and pushed into a random corner
                  (gap to the frame edge 0-4% of the frame)
mild_fill and extreme are rendered with each of 5 fills for the uncovered area:
    replicate  edge pixels repeated (OpenCV BORDER_REPLICATE)
    mirror     reflected (OpenCV BORDER_REFLECT_101)
    blur       the original photo at full frame size, Gaussian-blurred, sigma = 20% of its short side
    constant   one flat colour: the mean of the photo's outer border band (8% of its short side)
    realbg     real background of ANOTHER photo: the 4 corner squares (15% of its sides) of a
               round training sign from a different track, each stretched to one quarter of the frame
constant and realbg are TEST-ONLY fills (no training copy uses them), to expose fill tricks.

Training "corner copies" (optional, one per training photo; Speed 20 photos start from
augment.jitter like the defect copies): whole photo scaled 0.55-0.9, moved 50-100% of the way
toward one of 8 corner/edge positions, fill drawn per copy from replicate / mirror / blur
(or one fill forced, for the step-3 cross check). Same random draws whatever the fill.

    python -m research.offcentre --data ../Training_Set --step params
    python -m research.offcentre --data ../Training_Set --step 1
    python -m research.offcentre --data ../Training_Set --step config --config c15_none
    python -m research.offcentre --data ../Training_Set --step all        # every config, one at a time
    python -m research.offcentre --data ../Training_Set --step sheet
    python -m research.offcentre --step report
Outputs: Tests/offcentre/ (git-ignored).
"""

import argparse
import csv
import ctypes
import functools
import json
import pathlib
import sys
import time

import cv2
import joblib
import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, recall_score
from sklearn.model_selection import StratifiedGroupKFold, train_test_split

from pipeline import augment as A
from pipeline.config import PAIR
from pipeline.data import load_training_set
from pipeline.features import digit_features, stage1_features
from pipeline.training import build_augmented, extract

HERE = pathlib.Path(__file__).resolve().parent.parent          # Abdallah/
sys.path.insert(0, str(HERE))
import train  # noqa: E402  (fit_model: the exact training code of the shipped model)

OUT = HERE / "Tests" / "offcentre"
SAVED_SPLIT = HERE / "research" / "results" / "train_holdout_cv.json"

# ---------------------------------------------------------------- fixed settings
TEST_SEED = 2611            # test copies: rng = default_rng([TEST_SEED, photo index])
CORNER_SEED = 7             # training corner copies: one rng over the training photos in order
FILLS = ("replicate", "mirror", "blur", "constant", "realbg")
TRAIN_FILLS = ("replicate", "mirror", "blur")
BLUR_SIGMA = 0.20           # blur fill: sigma as a fraction of the photo's short side
BORDER_BAND = 0.08          # constant fill: outer band used for the mean colour
DONOR_PATCH = 0.15          # realbg fill: corner squares cut from the donor photo
DONOR_CLASSES = (0, 1, 2, 4)   # round signs only: their 15% corners hold no sign (triangles' do)
MILD_WINDOW = (0.80, 0.88)
MILD_SHIFT, MILD_SCALE = (0.05, 0.10), (0.9, 1.1)
EXTREME_SCALE, EXTREME_INSET = (0.5, 0.7), (0.0, 0.04)
CORNER_SCALE, CORNER_TOWARD = (0.55, 0.9), (0.5, 1.0)
MULTI = {0.15: (0.12, 0.18), 0.08: (0.05, 0.11), 0.0: (0.0, 0.03)}   # multi-crop copies per main crop

POSITIONS = {"top-left": (0, 0), "top": (.5, 0), "top-right": (1, 0), "left": (0, .5),
             "right": (1, .5), "bottom-left": (0, 1), "bottom": (.5, 1), "bottom-right": (1, 1)}
POS_NAMES = list(POSITIONS)
CORNERS = ("top-left", "top-right", "bottom-left", "bottom-right")
VARIANTS = (["normal", "mild_window"] + [f"mild_fill/{f}" for f in FILLS]
            + [f"extreme/{f}" for f in FILLS])

CONFIGS = {   # name: (main crop, corner-copy fills or None)
    "c15_none": (0.15, None), "c15_corner": (0.15, TRAIN_FILLS),
    "c08_none": (0.08, None), "c08_corner": (0.08, TRAIN_FILLS),
    "c00_none": (0.0, None), "c00_corner": (0.0, TRAIN_FILLS),
    "c15_corner_replicate": (0.15, ("replicate",)), "c15_corner_mirror": (0.15, ("mirror",)),
    "c15_corner_blur": (0.15, ("blur",)),
}
ORDER = list(CONFIGS)


# ============================================================== image operations
def _matrix(w, h, scale, shift_x, shift_y):
    """Scale the whole photo about its centre, then move it by (shift_x, shift_y) frame fractions."""
    M = cv2.getRotationMatrix2D((w / 2, h / 2), 0, scale)
    M[0, 2] += shift_x * w
    M[1, 2] += shift_y * h
    return M


def background(img, fill, donor=None):
    """The image laid behind the moved photo, for the fills that need one."""
    h, w = img.shape[:2]
    if fill == "blur":
        return cv2.GaussianBlur(img, (0, 0), BLUR_SIGMA * min(h, w), borderType=cv2.BORDER_REFLECT_101)
    if fill == "constant":
        b = max(1, int(round(BORDER_BAND * min(h, w))))
        band = np.concatenate([img[:b].reshape(-1, 3), img[h - b:].reshape(-1, 3),
                               img[b:h - b, :b].reshape(-1, 3), img[b:h - b, w - b:].reshape(-1, 3)])
        return np.broadcast_to(band.mean(0).astype(np.float32), img.shape)
    if fill == "realbg":
        hd, wd = donor.shape[:2]
        ph, pw = max(2, int(round(DONOR_PATCH * hd))), max(2, int(round(DONOR_PATCH * wd)))
        H2, W2 = (h + 1) // 2, (w + 1) // 2
        q = [donor[:ph, :pw], donor[:ph, wd - pw:], donor[hd - ph:, :pw], donor[hd - ph:, wd - pw:]]
        q = [cv2.resize(p, (W2, H2), interpolation=cv2.INTER_LINEAR) for p in q]
        return np.vstack([np.hstack(q[:2]), np.hstack(q[2:])])[:h, :w]
    raise ValueError(fill)


def place(img, scale, shift_x, shift_y, fill, donor=None):
    """Scale + move the whole photo inside its own frame; fill what it no longer covers."""
    h, w = img.shape[:2]
    M = _matrix(w, h, scale, shift_x, shift_y)
    if fill == "replicate":
        return cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    if fill == "mirror":
        return cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
    fg = cv2.warpAffine(img.astype(np.float32), M, (w, h), flags=cv2.INTER_LINEAR,
                        borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    a = cv2.warpAffine(np.ones((h, w), np.float32), M, (w, h), flags=cv2.INTER_LINEAR,
                       borderMode=cv2.BORDER_CONSTANT, borderValue=0)[..., None]
    out = fg + (1.0 - a) * background(img, fill, donor).astype(np.float32)   # fg is already alpha-weighted
    return np.clip(out + 0.5, 0, 255).astype(np.uint8)


def window(img, frac, pos):
    """Sub-window covering `frac` of the width and height at a corner/edge position, resized back."""
    h, w = img.shape[:2]
    ww, wh = max(1, int(round(frac * w))), max(1, int(round(frac * h)))
    ax, ay = POSITIONS[pos]
    x0, y0 = int(round(ax * (w - ww))), int(round(ay * (h - wh)))
    return cv2.resize(img[y0:y0 + wh, x0:x0 + ww], (w, h), interpolation=cv2.INTER_LINEAR), (x0, y0, ww, wh)


# ============================================================== data and split
class Data:
    """All photos + today's split (checked against the saved train.py result)."""

    def __init__(self, path):
        self.images, self.y, self.groups, self.names = load_training_set(path)
        y, groups = self.y, self.groups
        tracks, first = np.unique(groups, return_index=True)
        train_tracks, test_tracks = train_test_split(tracks, test_size=0.2, stratify=y[first], random_state=42)
        self.tr = np.flatnonzero(np.isin(groups, train_tracks))
        self.te = np.flatnonzero(np.isin(groups, test_tracks))
        self.train_y, self.train_groups = y[self.tr], groups[self.tr]
        cv = StratifiedGroupKFold(5, shuffle=True, random_state=42)
        self.folds = list(cv.split(self.train_y, self.train_y, self.train_groups))
        saved = json.loads(SAVED_SPLIT.read_text(encoding="utf-8"))
        assert sorted(test_tracks.tolist()) == saved["split"]["test_tracks"], "locked test differs"
        assert sorted(train_tracks.tolist()) == saved["split"]["training_tracks"], "training tracks differ"
        for (ft, fv), f in zip(self.folds, saved["folds"]):
            assert sorted(set(self.train_groups[fv].tolist())) == f["validation_tracks"], "fold differs"
        self.saved = saved
        self.partition = np.empty(len(y), dtype=object)
        self.partition[self.te] = "test"
        for k, (_, fv) in enumerate(self.folds, 1):
            self.partition[self.tr[fv]] = f"fold{k}"
        self.donor_pool = self.tr[np.isin(y[self.tr], DONOR_CLASSES)]
        self.params = [self._params(i) for i in range(len(y))]

    def _donor(self, rng, i):
        while True:
            d = int(self.donor_pool[rng.integers(len(self.donor_pool))])
            if self.groups[d] != self.groups[i]:
                return d

    def _params(self, i):
        """Every random draw of photo i's test copies (same whatever the config)."""
        rng = np.random.default_rng([TEST_SEED, i])
        p = {"wf": rng.uniform(*MILD_WINDOW), "wpos": POS_NAMES[int(rng.integers(8))]}
        ang, mag = rng.uniform(0, 2 * np.pi), rng.uniform(*MILD_SHIFT)
        p.update(ms=rng.uniform(*MILD_SCALE), mdx=mag * np.cos(ang), mdy=mag * np.sin(ang),
                 mdir=float(np.degrees(ang)), mdonor=self._donor(rng, i))
        s, corner, inset = rng.uniform(*EXTREME_SCALE), CORNERS[int(rng.integers(4))], rng.uniform(*EXTREME_INSET)
        sx, sy = (-1 if "left" in corner else 1), (-1 if "top" in corner else 1)
        p.update(es=s, ecorner=corner, einset=inset, edx=sx * ((1 - s) / 2 - inset),
                 edy=sy * ((1 - s) / 2 - inset), edonor=self._donor(rng, i))
        return p

    def variant(self, i, v):
        img, p = self.images[i], self.params[i]
        if v == "normal":
            return img
        if v == "mild_window":
            return window(img, p["wf"], p["wpos"])[0]
        kind, fill = v.split("/")
        if kind == "mild_fill":
            return place(img, p["ms"], p["mdx"], p["mdy"], fill, self.images[p["mdonor"]])
        return place(img, p["es"], p["edx"], p["edy"], fill, self.images[p["edonor"]])

    def write_params_csv(self, path):
        cols = ["file_name", "true_class", "partition", "variant", "fill", "scale", "shift_x", "shift_y",
                "placement", "window_frac", "corner_gap", "donor_file"]
        with open(path, "w", newline="", encoding="utf-8") as f:
            wr = csv.writer(f)
            wr.writerow(cols)
            for i, p in enumerate(self.params):
                base = [self.names[i], int(self.y[i]), self.partition[i]]
                img = self.images[i]
                _, (x0, y0, ww, wh) = window(img, p["wf"], p["wpos"])
                h, w = img.shape[:2]
                wr.writerow(base + ["mild_window", "none (no fill)", f"{w / ww:.4f}",
                                    f"{(w / 2 - x0) / ww - .5:.4f}", f"{(h / 2 - y0) / wh - .5:.4f}",
                                    f"window at {p['wpos']}", f"{p['wf']:.4f}", "", ""])
                for fill in FILLS:
                    wr.writerow(base + ["mild_fill", fill, f"{p['ms']:.4f}", f"{p['mdx']:.4f}", f"{p['mdy']:.4f}",
                                        f"direction {p['mdir']:.1f} deg", "", "",
                                        self.names[p["mdonor"]] if fill == "realbg" else ""])
                for fill in FILLS:
                    wr.writerow(base + ["extreme", fill, f"{p['es']:.4f}", f"{p['edx']:.4f}", f"{p['edy']:.4f}",
                                        f"corner {p['ecorner']}", "", f"{p['einset']:.4f}",
                                        self.names[p["edonor"]] if fill == "realbg" else ""])


# ============================================================== training corner copies
def corner_copies(images, y, fills, seed=CORNER_SEED):
    """One corner copy per training photo. Returns (images, parameter rows).
    The fill index is always drawn, so a forced single fill keeps every other draw identical."""
    rng = np.random.default_rng(seed)
    out, rows = [], []
    for im, lab in zip(images, y):
        base = A.jitter(im, rng) if lab == 0 else im
        k = int(rng.integers(len(TRAIN_FILLS)))
        s, pos, t = rng.uniform(*CORNER_SCALE), POS_NAMES[int(rng.integers(8))], rng.uniform(*CORNER_TOWARD)
        ax, ay = POSITIONS[pos]
        dx, dy = (2 * ax - 1) * t * (1 - s) / 2, (2 * ay - 1) * t * (1 - s) / 2
        fill = TRAIN_FILLS[k] if len(fills) == len(TRAIN_FILLS) else fills[0]
        out.append(place(base, s, dx, dy, fill))
        rows.append({"fill": fill, "scale": s, "position": pos, "toward": t, "shift_x": dx, "shift_y": dy,
                     "jittered": bool(lab == 0)})
    return out, rows


# ============================================================== features and training rows
class PairRows:
    """Digit features kept only for the rows stage 2 ever reads in training (Speed 20 / 30 rows).
    train.fit_model only indexes X2 with Speed 20/30 rows, so a plain array of exactly the same
    numbers reaches scikit-learn; other rows are never materialised (saves ~0.6 GB)."""

    def __init__(self, data, pos):
        self.data, self.pos = data, pos

    def __len__(self):
        return len(self.pos)

    def __getitem__(self, idx):
        p = self.pos[idx]
        if np.all(p >= 0):
            return self.data[p]
        return PairRows(self.data, p)


def free_mb():
    class MS(ctypes.Structure):
        _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("sullAvailExtendedVirtual", ctypes.c_ulonglong)]
    m = MS()
    m.dwLength = ctypes.sizeof(MS)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
    return m.ullAvailPhys / 2 ** 20


def wait_for_memory(need_mb=1500, max_minutes=20):
    for _ in range(max_minutes * 2):
        mb = free_mb()
        if mb >= need_mb:
            print(f"free memory {mb:.0f} MB: ok", flush=True)
            return mb
        print(f"free memory {mb:.0f} MB < {need_mb} MB: waiting 30 s", flush=True)
        time.sleep(30)
    raise SystemExit(f"not enough free memory after {max_minutes} min; stopped")


def training_matrices(d, crop, fills):
    """Same rows and order as train.training_rows (originals, Speed 20 jitter + defect copies,
    multi-crop copies), at main crop `crop`, plus corner copies at the end when `fills` is set."""
    imgs, y, groups = [d.images[i] for i in d.tr], d.train_y, d.train_groups
    src, extra, _ = build_augmented(imgs, y)
    blocks = [(imgs, y, groups, crop), (extra, y[src], groups[src], crop)]
    blocks += [(imgs, y, groups, c) for c in MULTI[crop]]
    corner_rows = []
    if fills:
        cimgs, corner_rows = corner_copies(imgs, y, fills)
        blocks.append((cimgs, y, groups, crop))
    n = sum(len(b[0]) for b in blocks)
    X1 = np.empty((n, 4544), np.float32)
    Y, G, X2parts, pos = [], [], [], np.full(n, -1, np.int64)
    start, npair = 0, 0
    for ims, yy, gg, c in blocks:
        X1[start:start + len(ims)] = extract(ims, functools.partial(stage1_features, crop=c))
        sel = np.flatnonzero(np.isin(yy, PAIR))
        X2parts.append(extract([ims[j] for j in sel], functools.partial(digit_features, crop=c)))
        pos[start + sel] = npair + np.arange(len(sel))
        npair += len(sel)
        Y.append(yy); G.append(gg)
        start += len(ims)
    counts = {"originals": len(imgs), "speed20_jitter_and_defect": len(extra),
              "multi_crop": len(imgs) * len(MULTI[crop]), "corner": len(corner_rows), "total": n}
    return X1, PairRows(np.vstack(X2parts), pos), np.concatenate(Y), np.concatenate(G), counts, corner_rows


def predict_variant(clf, d, idx, v, crop):
    ims = [d.variant(int(i), v) for i in idx]
    X1 = extract(ims, functools.partial(stage1_features, crop=crop))
    X2 = extract(ims, functools.partial(digit_features, crop=crop))
    return clf.predict_features(X1, X2)


def scores(y, pred):
    return {"accuracy": float(accuracy_score(y, pred)),
            "weighted_f1": float(f1_score(y, pred, average="weighted")),
            "errors": int(np.count_nonzero(y != pred)), "n_images": int(len(y)),
            "speed20_recall": float(recall_score(y, pred, labels=[0], average="macro", zero_division=0)),
            "confusion_matrix": confusion_matrix(y, pred, labels=range(5)).tolist()}


def digits(pred):
    return "".join(str(int(p)) for p in pred)


# ============================================================== steps
def step_params(d):
    OUT.mkdir(parents=True, exist_ok=True)
    d.write_params_csv(OUT / "test_copies_parameters.csv")
    print("wrote", OUT / "test_copies_parameters.csv")


def step1(d):
    """Shipped model.joblib (trained on the 5,550 fold photos) on the locked-test photos only."""
    t0 = time.time()
    model = joblib.load(HERE / "model.joblib")
    yt = d.y[d.te]
    res, preds = {}, {}
    for v in VARIANTS:
        p = predict_variant(model, d, d.te, v, 0.15)
        res[v], preds[v] = scores(yt, p), digits(p)
        print(f"{v:22s} acc {res[v]['accuracy']:.4f} wF1 {res[v]['weighted_f1']:.4f} "
              f"errors {res[v]['errors']} S20 recall {res[v]['speed20_recall']:.3f}", flush=True)
    saved = {r["file_name"]: r["predicted"] for r in d.saved["test_predictions"]}
    diff = sum(int(preds["normal"][k]) != saved[d.names[i]] for k, i in enumerate(d.te))
    # Reference: the old challenge set's off-centre copies (research/challenge.py, replicate fill)
    from research.challenge import build_challenge
    ch, kinds = build_challenge(d.images)
    sel = d.te[kinds[d.te] == "shift_scale"]
    pc = model.predict_features(extract([ch[i] for i in sel], stage1_features),
                                extract([ch[i] for i in sel], digit_features))
    out = {"model": "model.joblib (shipped)", "partition": "locked test, 1,410 photos", "variants": res,
           "normal_answers_different_from_saved_train_run": int(diff),
           "challenge_shift_scale_on_locked_test": scores(d.y[sel], pc),
           "predictions": {"files": [d.names[i] for i in d.te], **preds},
           "seconds": time.time() - t0}
    print("normal answers that differ from train_holdout_cv.json:", diff)
    print("old challenge shift_scale on locked test:", out["challenge_shift_scale_on_locked_test"]["accuracy"],
          len(sel), "photos")
    (OUT / "runs").mkdir(parents=True, exist_ok=True)
    (OUT / "runs" / "step1_shipped.json").write_text(json.dumps(out, indent=1), encoding="utf-8")


def run_config(d, name):
    crop, fills = CONFIGS[name]
    t0 = time.time()
    print(f"=== {name}: crop {crop}, multi-crops {MULTI[crop]}, corner fills {fills}", flush=True)
    X1, X2, Y, G, counts, corner_rows = training_matrices(d, crop, fills)
    print(f"training rows {counts} ({time.time() - t0:.0f}s, free {free_mb():.0f} MB)", flush=True)
    ty, tg = d.train_y, d.train_groups
    fold_pred = {v: np.empty_like(ty) for v in VARIANTS}
    per_fold, fold_rows = [], []
    for k, (ft, fv) in enumerate(d.folds, 1):
        t1 = time.time()
        keep = np.isin(G, tg[ft])
        assert not set(G[keep]) & set(tg[fv])
        fold_rows.append(int(keep.sum()))
        clf = train.fit_model(X1[keep], X2[keep], Y[keep], G[keep], ty[ft], tg[ft])
        for v in VARIANTS:
            fold_pred[v][fv] = predict_variant(clf, d, d.tr[fv], v, crop)
        per_fold.append({"fold": k, "errors_normal": int(np.count_nonzero(fold_pred["normal"][fv] != ty[fv])),
                         "errors_extreme_replicate": int(np.count_nonzero(fold_pred["extreme/replicate"][fv] != ty[fv])),
                         "seconds": time.time() - t1})
        print(f"fold {k}: normal errors {per_fold[-1]['errors_normal']}, extreme/replicate errors "
              f"{per_fold[-1]['errors_extreme_replicate']} ({time.time() - t1:.0f}s, free {free_mb():.0f} MB)",
              flush=True)
        del clf
    t1 = time.time()
    model = train.fit_model(X1, X2, Y, G, ty, tg)
    del X1, X2
    yt = d.y[d.te]
    test_pred = {v: predict_variant(model, d, d.te, v, crop) for v in VARIANTS}
    print(f"final fit + test ({time.time() - t1:.0f}s)", flush=True)

    saved_val = {r["file_name"]: r["predicted"] for r in d.saved["validation_predictions"]}
    saved_test = {r["file_name"]: r["predicted"] for r in d.saved["test_predictions"]}
    out = {
        "name": name, "main_crop": crop, "multi_crops": list(MULTI[crop]),
        "corner_fills": list(fills) if fills else None, "training_rows": counts,
        "fold_training_rows": fold_rows, "per_fold": per_fold,
        "folds": {v: scores(ty, fold_pred[v]) for v in VARIANTS},
        "test": {v: scores(yt, test_pred[v]) for v in VARIANTS},
        "normal_answers_different_from_shipped_run": {
            "folds": int(sum(int(p) != saved_val[d.names[i]] for p, i in zip(fold_pred["normal"], d.tr))),
            "test": int(sum(int(p) != saved_test[d.names[i]] for p, i in zip(test_pred["normal"], d.te)))},
        "predictions": {"fold_files": [d.names[i] for i in d.tr], "test_files": [d.names[i] for i in d.te],
                        "folds": {v: digits(fold_pred[v]) for v in VARIANTS},
                        "test": {v: digits(test_pred[v]) for v in VARIANTS}},
        "seconds": time.time() - t0,
    }
    if fills:
        rows = corner_rows
        out["corner_copy_fill_counts"] = {f: sum(r["fill"] == f for r in rows) for f in TRAIN_FILLS}
        with open(OUT / "runs" / f"{name}_corner_copies.csv", "w", newline="", encoding="utf-8") as f:
            wr = csv.writer(f)
            wr.writerow(["source_file", "true_class", "fill", "scale", "position", "toward", "shift_x",
                         "shift_y", "jittered_first"])
            for i, r in zip(d.tr, rows):
                wr.writerow([d.names[i], int(d.y[i]), r["fill"], f"{r['scale']:.4f}", r["position"],
                             f"{r['toward']:.4f}", f"{r['shift_x']:.4f}", f"{r['shift_y']:.4f}", r["jittered"]])
    (OUT / "runs" / f"{name}.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    f, t = out["folds"]["normal"], out["test"]["normal"]
    print(f"{name}: folds normal errors {f['errors']} per fold {[p['errors_normal'] for p in per_fold]}, "
          f"test normal errors {t['errors']}; answers differing from shipped run "
          f"{out['normal_answers_different_from_shipped_run']}; {out['seconds']:.0f}s", flush=True)
    return out


def step_sheet(d):
    """One PNG: example test copies of every variant/fill, and example training corner copies."""
    T, LBL = 84, 200
    font = cv2.FONT_HERSHEY_SIMPLEX

    def tile(img, text=None):
        t = cv2.resize(img, (T, T), interpolation=cv2.INTER_NEAREST if min(img.shape[:2]) < T else cv2.INTER_AREA)
        return cv2.copyMakeBorder(t, 2, 2, 2, 2, cv2.BORDER_CONSTANT, value=(255, 255, 255))

    def label(text, width, height=T + 4):
        canvas = np.full((height, width, 3), 255, np.uint8)
        for k, line in enumerate(text.split("\n")):
            cv2.putText(canvas, line, (4, 18 + 16 * k), font, 0.42, (0, 0, 0), 1, cv2.LINE_AA)
        return canvas

    # Example photos: one locked-test photo per class, a mid-sized frame
    picks = []
    for c in range(5):
        idx = d.te[d.y[d.te] == c]
        sizes = np.array([min(d.images[i].shape[:2]) for i in idx])
        picks.append(int(idx[np.argsort(sizes)[int(len(sizes) * 0.8)]]))
    heads = ["normal", "mild\nwindow"] + [f"mild-fill\n{f}" for f in FILLS] + [f"extreme\n{f}" for f in FILLS]
    rows = [np.hstack([label("TEST COPIES", LBL, 40)] + [label(h, T + 4, 40) for h in heads])]
    for i in picks:
        rows.append(np.hstack([label(f"{d.names[i][:-4]}\nclass {d.y[i]}", LBL)]
                              + [tile(d.variant(i, v)) for v in VARIANTS]))
    width = rows[0].shape[1]
    rows.append(np.full((14, width, 3), 255, np.uint8))
    # Training corner copies: same draws, shown in each of the 3 training fills
    tr_heads = ["original"] + [f"corner copy\n{f}" for f in TRAIN_FILLS]
    block = [np.hstack([label("TRAINING CORNER COPIES\n(same copy in each fill)", LBL, 40)]
                       + [label(h, T + 4, 40) for h in tr_heads])]
    tr_picks = []
    for c in range(5):
        idx = np.flatnonzero(d.train_y == c)
        sizes = np.array([min(d.images[d.tr[j]].shape[:2]) for j in idx])
        tr_picks.append(int(idx[np.argsort(sizes)[int(len(sizes) * 0.8)]]))
    imgs, yy = [d.images[d.tr[j]] for j in range(len(d.tr))], d.train_y
    copies = {f: corner_copies(imgs, yy, (f,))[0] for f in TRAIN_FILLS}
    _, rows_mixed = corner_copies(imgs, yy, TRAIN_FILLS)
    for j in tr_picks:
        r = rows_mixed[j]
        text = (f"{d.names[d.tr[j]][:-4]}\nscale {r['scale']:.2f} {r['position']}\nused in training: {r['fill']}"
                + ("\n(jittered first)" if r["jittered"] else ""))
        block.append(np.hstack([label(text, LBL), tile(imgs[j])] + [tile(copies[f][j]) for f in TRAIN_FILLS]))
    block = np.vstack(block)
    block = np.hstack([block, np.full((block.shape[0], width - block.shape[1], 3), 255, np.uint8)])
    sheet = np.vstack(rows + [block])
    cv2.imwrite(str(OUT / "examples.png"), sheet)
    print("wrote", OUT / "examples.png", sheet.shape)


def step_report():
    runs = OUT / "runs"
    res = {"settings": {
        "split": "train.py seed 42: locked test 47 signs / 1,410 photos; StratifiedGroupKFold(5, shuffle=True, "
                 "random_state=42) over 185 signs / 5,550 photos",
        "test_seed": TEST_SEED, "corner_seed": CORNER_SEED, "fills": FILLS, "training_fills": TRAIN_FILLS,
        "blur_sigma_fraction_of_short_side": BLUR_SIGMA, "constant_border_band": BORDER_BAND,
        "realbg_corner_patch": DONOR_PATCH, "realbg_donor_classes": DONOR_CLASSES,
        "mild_window_fraction": MILD_WINDOW, "mild_fill_shift": MILD_SHIFT, "mild_fill_scale": MILD_SCALE,
        "extreme_scale": EXTREME_SCALE, "extreme_corner_gap": EXTREME_INSET,
        "corner_copy_scale": CORNER_SCALE, "corner_copy_toward": CORNER_TOWARD,
        "multi_crops": {str(k): v for k, v in MULTI.items()}}}
    p = runs / "step1_shipped.json"
    if p.exists():
        s = json.loads(p.read_text(encoding="utf-8"))
        s.pop("predictions", None)
        res["step1_shipped_model_locked_test"] = s
    res["configs"] = {}
    saved = json.loads(SAVED_SPLIT.read_text(encoding="utf-8"))
    true = {r["file_name"]: r["true"] for r in saved["validation_predictions"] + saved["test_predictions"]}
    base = None
    for name in ORDER:
        p = runs / f"{name}.json"
        if p.exists():
            s = json.loads(p.read_text(encoding="utf-8"))
            pr = s.pop("predictions")
            if name == "c15_none":
                base = pr
            if base is not None:     # normal photos fixed / broken compared with today's setup (c15_none)
                s["normal_vs_today"] = {}
                for part, files in (("folds", "fold_files"), ("test", "test_files")):
                    y = [true[n] for n in pr[files]]
                    a, b = base[part]["normal"], pr[part]["normal"]
                    s["normal_vs_today"][part] = {
                        "fixed": sum(int(u) != t and int(v) == t for u, v, t in zip(a, b, y)),
                        "broken": sum(int(u) == t and int(v) != t for u, v, t in zip(a, b, y))}
            res["configs"][name] = s
    if "c15_none" in res["configs"]:
        c = res["configs"]["c15_none"]
        res["sanity_check_c15_none"] = {
            "fold_mistakes": [f["errors_normal"] for f in c["per_fold"]], "expected_fold_mistakes": [2, 3, 8, 7, 18],
            "test_mistakes": c["test"]["normal"]["errors"], "expected_test_mistakes": 2,
            "answers_different_from_train_holdout_cv_json": c["normal_answers_different_from_shipped_run"],
            "reproduced": [f["errors_normal"] for f in c["per_fold"]] == [2, 3, 8, 7, 18]
                          and c["test"]["normal"]["errors"] == 2}
    res["compute_seconds"] = {n: round(c["seconds"]) for n, c in res["configs"].items()}
    (OUT / "results.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print("wrote", OUT / "results.json")

    print_tables(res)


LABEL = {"c15_none": "15%, none (today)", "c15_corner": "15%, with", "c08_none": "8%, none",
         "c08_corner": "8%, with", "c00_none": "0%, none", "c00_corner": "0%, with"}
FILL_LABEL = {"replicate": "replicate", "mirror": "mirror", "blur": "blur", "constant": "constant*",
              "realbg": "real bg*"}


def print_tables(res):
    """Markdown tables for RESULTS.md (printed to stdout)."""
    acc = lambda m: f"{100 * m['accuracy']:.1f}% ({m['errors']})"            # noqa: E731
    rec = lambda m: f"{100 * m['speed20_recall']:.0f}%"                       # noqa: E731
    head = (["normal", "mild window"] + [f"mild fill {FILL_LABEL[f]}" for f in FILLS]
            + [f"extreme {FILL_LABEL[f]}" for f in FILLS])
    cfg = res["configs"]
    if "step1_shipped_model_locked_test" in res:
        print("\n### Step 1 table\n")
        print("| Test copy | Fill | Accuracy | Weighted F1 | Mistakes (of 1,410) | Speed 20 recall (of 30) |")
        print("| --- | --- | ---: | ---: | ---: | ---: |")
        for v, m in res["step1_shipped_model_locked_test"]["variants"].items():
            kind, _, fill = v.partition("/")
            print(f"| {kind.replace('_', ' ')} | {FILL_LABEL.get(fill, '-')} | {100 * m['accuracy']:.1f}% | "
                  f"{m['weighted_f1']:.3f} | {m['errors']} | {rec(m)} |")
    six = [n for n in LABEL if n in cfg]
    print("\n### Headline\n")
    print("| Crop, corner copies | Folds normal: mistakes / wF1 / S20 | Folds mild window | Folds mild fill (avg 5) "
          "| Folds extreme (avg 5) | Test normal: mistakes / S20 | Test mild window | Test mild fill (avg 5) "
          "| Test extreme (avg 5) |")
    print("| --- | --- | ---: | ---: | ---: | --- | ---: | ---: | ---: |")
    for n in six:
        f, t = cfg[n]["folds"], cfg[n]["test"]
        avg = lambda part, k: 100 * np.mean([part[f"{k}/{x}"]["accuracy"] for x in FILLS])   # noqa: E731
        print(f"| {LABEL[n]} | {f['normal']['errors']} / {f['normal']['weighted_f1']:.4f} / {rec(f['normal'])} | "
              f"{100 * f['mild_window']['accuracy']:.1f}% | {avg(f, 'mild_fill'):.1f}% | {avg(f, 'extreme'):.1f}% | "
              f"{t['normal']['errors']} / {rec(t['normal'])} | {100 * t['mild_window']['accuracy']:.1f}% | "
              f"{avg(t, 'mild_fill'):.1f}% | {avg(t, 'extreme'):.1f}% |")
    for part, title in (("folds", "5 folds pooled, 5,550 photos"), ("test", "locked test, 1,410 photos")):
        for what, fn in (("accuracy (mistakes)", acc), ("Speed 20 recall", rec)):
            print(f"\n### Step 2, {title}: {what}\n")
            print("| Crop, corner copies | " + " | ".join(head) + " |")
            print("| --- |" + " ---: |" * len(head))
            for n in six:
                print(f"| {LABEL[n]} | " + " | ".join(fn(cfg[n][part][v]) for v in VARIANTS) + " |")
        print(f"\n### Step 2, {title}: weighted F1, normal photos\n")
        print("| Crop, corner copies | weighted F1 | mistakes |")
        print("| --- | ---: | ---: |")
        for n in six:
            m = cfg[n][part]["normal"]
            print(f"| {LABEL[n]} | {m['weighted_f1']:.4f} | {m['errors']} |")
    cross = [("no corner copies", "c15_none"), ("replicate only", "c15_corner_replicate"),
             ("mirror only", "c15_corner_mirror"), ("blur only", "c15_corner_blur"),
             ("mixed (replicate / mirror / blur)", "c15_corner")]
    for part, title in (("folds", "5 folds pooled, 5,550 photos"), ("test", "locked test, 1,410 photos")):
        print(f"\n### Step 3 cross table, crop 15%, extreme test copies, {title}: accuracy (mistakes)\n")
        print("| Training corner copies | " + " | ".join(f"test fill {FILL_LABEL[f]}" for f in FILLS)
              + " | average | normal photos (mistakes) |")
        print("| --- |" + " ---: |" * (len(FILLS) + 2))
        for lab, n in cross:
            if n in cfg:
                c = cfg[n][part]
                print(f"| {lab} | " + " | ".join(acc(c[f'extreme/{f}']) for f in FILLS)
                      + f" | {100 * np.mean([c[f'extreme/{f}']['accuracy'] for f in FILLS]):.1f}% | "
                      f"{c['normal']['errors']} |")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default=str(HERE.parent / "Training_Set"))
    ap.add_argument("--step", required=True, choices=["params", "1", "config", "all", "sheet", "report"])
    ap.add_argument("--config", choices=ORDER)
    ap.add_argument("--configs", nargs="*", choices=ORDER, help="for --step all: which ones, in order")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "runs").mkdir(exist_ok=True)
    if args.step == "report":
        return step_report()
    t0 = time.time()
    d = Data(args.data)
    print(f"data + split checked ({time.time() - t0:.0f}s): {len(d.tr)} fold photos, {len(d.te)} test photos",
          flush=True)
    if args.step == "params":
        step_params(d)
    elif args.step == "1":
        step1(d)
    elif args.step == "sheet":
        step_sheet(d)
    elif args.step == "config":
        wait_for_memory()
        run_config(d, args.config)
    else:
        for name in args.configs or ORDER:
            if (OUT / "runs" / f"{name}.json").exists():
                print(f"{name}: already done, skipped", flush=True)
                continue
            wait_for_memory()
            run_config(d, name)
    print(f"total {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
