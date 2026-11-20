"""
common.py - what every exploration script shares (Task 2: look for a pipeline that beats today's).

Rules this code keeps (see exploration/README.md):
- Every split is by physical sign. A fold or test model trains only on rows (originals AND their
  copies) whose sign is in its training part.
- Copies are drawn ONCE for all 6,960 photos with train.py's own recipe and seeds
  (pipeline.training.build_augmented, seed 0), exactly as comparison/run_abdallah.py does, so the
  rows are the same ones the baseline run uses.
- Nothing here reads a split's test photos or the outside test; those are scored only by
  exploration/final_scores.py, after CHOICE.md is written.

Memory: the laptop often has < 2 GB free, so feature blocks are kept as float16 and the
scaler + PCA step can be done in chunks (LeanPCA) instead of sklearn's copy-heavy version.
"""
import functools
import json
import os
import pathlib
import sys
import threading
import time

os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "4")
sys.dont_write_bytecode = True

HERE = pathlib.Path(__file__).resolve().parent
ABD = HERE.parent
if str(ABD) not in sys.path:
    sys.path.insert(0, str(ABD))

import numpy as np                                   # noqa: E402
from threadpoolctl import threadpool_limits          # noqa: E402

threadpool_limits(int(os.environ.get("OPENBLAS_NUM_THREADS", "4")))   # also works if numpy was imported first
from joblib import Parallel, delayed                 # noqa: E402
from scipy.linalg import eigh                        # noqa: E402
from sklearn.svm import SVC                          # noqa: E402

from pipeline.config import MULTI_CROPS, PAIR        # noqa: E402
from pipeline.data import load_training_set          # noqa: E402
from pipeline.training import build_augmented        # noqa: E402

SPLITS_FILE = ABD / "comparison" / "splits" / "all_splits.json"
TRAIN_DIR = ABD / "images" / "training_set"
CACHE = HERE / "cache"
RESULTS = HERE / "results"

# Screening sets: fold scores only. 'P10' = 10 splits used to screen 20/30 ideas,
# 'S4' = 4 splits for the (heavier) 5-class screens. Chosen before any result, to mix families.
SCREEN_SETS = {
    "P10": ["new01_s0", "new02_s0", "new03_s0", "new04_s0", "new05_s0", "locked_s0",
            "ali_01", "ali_02", "ali_03", "ali_04"],
    "S4": ["new01_s0", "new02_s0", "locked_s0", "ali_01"],
}


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# ----------------------------------------------------------------------------- data
@functools.lru_cache(maxsize=1)
def photos():
    """(images, y, groups, names) of the 6,960 training photos, in load order."""
    images, y, groups, names = load_training_set(TRAIN_DIR)
    assert len(y) == 6960
    return images, y, groups, names


@functools.lru_cache(maxsize=1)
def copies():
    """(src, extra_images, kind) = train.py's copies, drawn once for all 6,960 photos (seed 0).
    src[i] = index of the original each extra copy was made from."""
    images, y, _, _ = photos()
    return build_augmented(images, y)


def all_splits():
    return json.loads(SPLITS_FILE.read_text(encoding="utf-8"))["splits"]


def split_by_id(ids=None):
    s = {d["id"]: d for d in all_splits()}
    return s if ids is None else {i: s[i] for i in ids}


def fold_of_photo(split, groups):
    """1-5 for pool photos, 0 for the split's test photos."""
    f = split["fold_of_track"]
    return np.array([f.get(g, 0) for g in groups])


# ----------------------------------------------------------------------------- rows
def row_table(labels=None, crops=MULTI_CROPS, all_originals=True):
    """Describe every training row as (source photo index, which image, crop).
    Order = train.training_rows: originals, extra copies, then each multi-crop of the originals.
    labels: keep only copies whose class is in `labels` (e.g. PAIR). Originals: all 6,960 if
    all_originals (routed photos of any class may need scoring), else only those classes.
    Returns dict of arrays: src (photo index), kind ('orig'|'extra'|'crop'), ref (index into the
    image list of that kind), crop (border fraction)."""
    _, y, _, _ = photos()
    src_x, _, _ = copies()
    n = len(y)
    o_all = np.arange(n) if labels is None else np.flatnonzero(np.isin(y, labels))
    o = np.arange(n) if all_originals else o_all
    src, kind, ref, crop = [o], [np.full(len(o), "orig")], [o], [np.full(len(o), 0.15)]
    keep = np.ones(len(src_x), bool) if labels is None else np.isin(y[src_x], labels)
    e = np.flatnonzero(keep)
    src.append(src_x[e]); kind.append(np.full(len(e), "extra")); ref.append(e); crop.append(np.full(len(e), 0.15))
    for c in crops:
        src.append(o_all); kind.append(np.full(len(o_all), "crop")); ref.append(o_all); crop.append(np.full(len(o_all), c))
    return {"src": np.concatenate(src), "kind": np.concatenate(kind), "ref": np.concatenate(ref),
            "crop": np.concatenate(crop)}


def extract_rows(feature_fn, table, n_jobs=8, dtype=np.float16, batch=1000):
    """feature_fn(img, crop=...) for every row of `table` -> (rows x dims) array of `dtype`.
    Filled in batches so the float32 intermediate never exceeds `batch` rows."""
    images, _, _, _ = photos()
    _, extra, _ = copies()

    def one(i):
        img = extra[table["ref"][i]] if table["kind"][i] == "extra" else images[table["ref"][i]]
        return feature_fn(img, crop=float(table["crop"][i]))

    n = len(table["src"])
    first = np.asarray(one(0), np.float32).ravel()
    out = np.empty((n, first.size), dtype)
    with Parallel(n_jobs=n_jobs, backend="threading") as par:
        for s in range(0, n, batch):
            idx = range(s, min(n, s + batch))
            out[s:s + len(idx)] = np.stack([np.asarray(v, np.float32).ravel() for v in
                                            par(delayed(one)(i) for i in idx)]).astype(dtype)
    return out


_ROWS = {}


def rows(name, feature_fn, labels=None, crops=MULTI_CROPS, all_originals=True, **kw):
    """Feature rows for `feature_fn`, kept in memory for this process only (no disk cache:
    the disk is nearly full). Returns (X float16, table)."""
    key = (name, None if labels is None else tuple(labels), tuple(crops), all_originals)
    if key not in _ROWS:
        t = time.time()
        table = row_table(labels, crops, all_originals)
        X = extract_rows(feature_fn, table, **kw)
        _ROWS[key] = (X, table)
        log(f"rows {name}: {X.shape}, {X.nbytes / 1e6:.0f} MB in memory ({time.time() - t:.0f}s)")
    return _ROWS[key]


def drop_rows():
    _ROWS.clear()


# ----------------------------------------------------------------------------- lean scaler + PCA + SVM
BLAS_LOCK = threading.RLock()     # concurrent LAPACK/BLAS calls from several Python threads crashed (access violation)


class LeanPCA:
    """StandardScaler + exact PCA computed in row chunks (low memory). Same maths as
    make_pipeline(StandardScaler(), PCA(k)) up to the randomized-vs-exact PCA solver."""

    def __init__(self, k=192, chunk=3000):
        self.k, self.chunk = k, chunk

    def fit(self, X, rows):
        with BLAS_LOCK:
            return self._fit(X, rows)

    def _fit(self, X, rows):
        d = X.shape[1]
        s1 = np.zeros(d); s2 = np.zeros(d)
        for c in range(0, len(rows), self.chunk):
            A = np.asarray(X[rows[c:c + self.chunk]], np.float32)
            s1 += A.sum(0, dtype=np.float64)
            s2 += (A * A).sum(0, dtype=np.float64)
        n = len(rows)
        self.mean_ = (s1 / n).astype(np.float32)
        var = np.maximum(s2 / n - (s1 / n) ** 2, 0)
        sd = np.sqrt(var)
        sd[sd < 1e-12] = 1.0
        self.scale_ = sd.astype(np.float32)
        cov = np.zeros((d, d), np.float32)
        for c in range(0, len(rows), self.chunk):
            Z = (np.asarray(X[rows[c:c + self.chunk]], np.float32) - self.mean_) / self.scale_
            cov += Z.T @ Z
            del Z
        cov /= max(n - 1, 1)
        k = min(self.k, d)
        if d <= 1200:
            w, V = eigh(cov, subset_by_index=[d - k, d - 1], overwrite_a=True, check_finite=False)
            w, V = w[::-1], V[:, ::-1]
        else:                                        # randomized subspace iteration on the covariance
            rng = np.random.default_rng(0)
            Q = rng.standard_normal((d, k + 32)).astype(np.float32)
            for _ in range(7):
                Q, _ = np.linalg.qr(cov @ Q)
            w, U = np.linalg.eigh(Q.T @ (cov @ Q))
            w, V = w[::-1][:k], (Q @ U)[:, ::-1][:, :k]
        del cov
        self.components_ = np.ascontiguousarray(V, np.float32)       # d x k, strongest first
        self.explained_ = w
        return self

    def transform(self, X, rows=None):
        with BLAS_LOCK:
            return self._transform(X, rows)

    def _transform(self, X, rows=None):
        rows = np.arange(len(X)) if rows is None else rows
        out = np.empty((len(rows), self.components_.shape[1]), np.float32)
        for c in range(0, len(rows), self.chunk):
            Z = (np.asarray(X[rows[c:c + self.chunk]], np.float32) - self.mean_) / self.scale_
            out[c:c + len(Z)] = Z @ self.components_
        return out


class LeanSVM:
    """LeanPCA -> RBF SVC(C, gamma='scale', balanced). fit(X, rows, labels)."""

    def __init__(self, k=192, C=10.0, cache_size=100, class_weight="balanced", gamma="scale", **svc):
        self.pca = LeanPCA(k)
        self.svc = SVC(C=C, gamma=gamma, class_weight=class_weight, cache_size=cache_size, **svc)

    def fit(self, X, rows, labels):
        self.pca.fit(X, rows)
        self.svc.fit(self.pca.transform(X, rows), labels)
        return self

    def decision_function(self, X, rows=None):
        return self.svc.decision_function(self.pca.transform(X, rows))

    def predict(self, X, rows=None):
        return self.svc.predict(self.pca.transform(X, rows))


def pair_score_ovo(svc, Z):
    """The (0, 1) one-vs-one score of a fitted 5-class SVC (positive leans Speed 20)."""
    old = svc.decision_function_shape
    svc.decision_function_shape = "ovo"
    try:
        return svc.decision_function(Z)[:, 0]
    finally:
        svc.decision_function_shape = old


# ----------------------------------------------------------------------------- scoring
def weighted_f1(y, p):
    from sklearn.metrics import f1_score
    return float(f1_score(y, p, average="weighted"))


def free_commit_gb():
    """Free commit charge (GB) on Windows, or None. Used to back off when memory is short."""
    try:
        import ctypes

        class MS(ctypes.Structure):
            _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                        ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                        ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                        ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                        ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
        m = MS(); m.dwLength = ctypes.sizeof(MS)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
        return m.ullAvailPageFile / 1e9, m.ullAvailPhys / 1e9
    except Exception:
        return None


def wait_for_memory(min_commit_gb=1.2, poll=30):
    """Block until at least `min_commit_gb` of commit charge is free."""
    while True:
        r = free_commit_gb()
        if r is None or r[0] >= min_commit_gb:
            return
        log(f"waiting for memory: commit free {r[0]:.2f} GB, RAM free {r[1]:.2f} GB")
        time.sleep(poll)
