"""
full.py - a candidate pipeline end to end, same protocol as comparison/run_abdallah.py, on the 5 splits.

    py -3.13 -m Techniques.full <config name> [--tests]        (from Abdallah/)

Training rows = train.py recipe: originals + Speed 20 jitter x10 + one defect copy each + 12%/18% crop
copies; copies follow their source sign. Model = train.fit_model structure (stage 1, stage-2 specialist,
logistic combiner fitted on inner 5-fold grouped out-of-fold scores) with swappable features/classifiers.
Folds always; --tests also fits one model per split on all non-test signs and scores its test + the
outside test (only for finalists, after FINALISTS.md is written).
Writes Techniques/results/full/<name>.json in the comparison layout.
"""
import argparse
import functools
import json
import os
import pathlib
import sys
import time

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
from exploration import common as E  # noqa: E402
import numpy as np  # noqa: E402
from joblib import Parallel, delayed  # noqa: E402
from sklearn.decomposition import PCA  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.model_selection import StratifiedGroupKFold  # noqa: E402
from sklearn.pipeline import make_pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402
from sklearn.svm import SVC  # noqa: E402

from comparison import common as C  # noqa: E402
from pipeline.config import MULTI_CROPS, PAIR  # noqa: E402
from pipeline.images import decode_image  # noqa: E402
from Techniques import feats as F  # noqa: E402
from Techniques.screen import SPLITS  # noqa: E402

OUT = HERE / "results" / "full"
OUT.mkdir(parents=True, exist_ok=True)


class GammaSVC(SVC):
    """SVC whose gamma = mult / (n_features * X.var()) ('scale' times a multiplier)."""

    def __init__(self, mult=1.0, C=10.0, kernel="rbf", degree=3, class_weight="balanced", cache_size=200):
        super().__init__(C=C, kernel=kernel, degree=degree, class_weight=class_weight, cache_size=cache_size)
        self.mult = mult

    def fit(self, X, y, sample_weight=None):
        self.gamma = self.mult / (X.shape[1] * X.var()) if self.mult != 1.0 else "scale"
        return super().fit(X, y, sample_weight)


def make_model(spec):
    """spec = {"pca": k, "C": c, "gamma": mult, "kernel": "rbf"} -> scaler -> PCA -> SVM."""
    steps = [StandardScaler()]
    if spec.get("pca"):
        steps.append(PCA(n_components=spec["pca"], svd_solver="randomized", random_state=0))
    if spec.get("gamma", 1.0) == 1.0 and spec.get("kernel", "rbf") == "rbf":
        steps.append(SVC(C=spec.get("C", 10.0), gamma="scale", class_weight="balanced"))
    else:
        steps.append(GammaSVC(spec.get("gamma", 1.0), spec.get("C", 10.0), spec.get("kernel", "rbf")))
    return make_pipeline(*steps)


def pair_score(m, X):
    svc = m[-1]
    old = svc.decision_function_shape
    svc.decision_function_shape = "ovo"
    try:
        return m.decision_function(X)[:, 0]
    finally:
        svc.decision_function_shape = old


NT = 192   # length of the template "ink thumbnail" appended to the stage-2 features when cfg["templates"]


def _templates(X2, Y, G, rows):
    from research.exp_digit_templates import TemplateMatcher
    return TemplateMatcher(np.asarray(X2[rows, -NT:], np.float32), Y[rows], G[rows])


class TwoStage:
    def __init__(self, cfg, combiner):
        self.cfg, self.combiner = cfg, combiner
        self.nt = NT if cfg.get("templates") else 0

    def fit(self, X1, Y, X2p, Yp, Gp=None, orig_p=None):
        d2 = X2p.shape[1] - self.nt
        self.s1 = make_model(self.cfg["s1_model"]).fit(X1, Y)
        self.s2 = make_model(self.cfg["s2_model"]).fit(X2p[:, :d2], Yp)
        if self.nt:
            self.tm = _templates(X2p, Yp, Gp, orig_p)
        return self

    def scores(self, X1, X2):
        d2 = X2.shape[1] - self.nt
        cols = [pair_score(self.s1, X1), self.s2.decision_function(X2[:, :d2])]
        if self.nt:
            cols.append(self.tm.decision_function(np.asarray(X2[:, d2:], np.float32)))
        return np.column_stack(cols)

    def predict(self, X1, X2):
        pred = self.s1.predict(X1).astype(int)
        r = np.isin(pred, PAIR)
        if r.any() and self.cfg.get("two_stage", True):
            S = self.scores(X1[r], X2[r])
            if self.cfg.get("combiner", "logistic") == "specialist":
                is30 = (S[:, 1] > 0).astype(int)          # binary SVC: positive = classes_[1] = Speed 30
            else:
                is30 = self.combiner.predict(S)
            pred[r] = np.where(is30 == 1, PAIR[1], PAIR[0])
        return pred


def fit_model(cfg, X1, Y, G, y, groups, X2p, pidx):
    """Same structure as train.fit_model. The first len(y) rows are the originals, in the order of y.
    Stage-2 features are given only for the Speed 20/30 rows: X2p[j] belongs to row pidx[j] (sorted)."""
    pair = np.isin(Y, PAIR)
    assert np.array_equal(pidx, np.flatnonzero(pair))
    is_orig = np.arange(len(Y)) < len(y)
    at = lambda rows: X2p[np.searchsorted(pidx, rows)]          # stage-2 features of these (pair) rows
    combiner = None
    if cfg.get("two_stage", True) and cfg.get("combiner", "logistic") == "logistic":
        orig = np.flatnonzero(np.isin(y, PAIR))
        sc, is30 = [], []
        for _, te in StratifiedGroupKFold(5, shuffle=True, random_state=0).split(orig, y[orig], groups[orig]):
            keep = ~np.isin(G, groups[orig[te]])
            kp = np.flatnonzero(keep & pair)
            inner = TwoStage(cfg, None).fit(X1[keep], Y[keep], at(kp), Y[kp], G[kp], is_orig[kp])
            rows = orig[te]
            sc.append(inner.scores(X1[rows], at(rows)))
            is30.append(y[rows] == PAIR[1])
            del inner
        combiner = LogisticRegression(C=1.0).fit(np.vstack(sc), np.concatenate(is30).astype(int))
    return TwoStage(cfg, combiner).fit(X1, Y, X2p, Y[pidx], G[pidx], is_orig[pidx])


def ext(fn, ims):
    return np.stack(Parallel(8, backend="threading")(delayed(fn)(im) for im in ims)).astype(np.float32)


def stage2_fn(cfg):
    from exploration import opinions as O
    parts = [getattr(O, p) if isinstance(p, str) else F.build(p) for p in cfg["s2_feats"]]
    if cfg.get("templates"):
        parts.append(O.ink_thumb)                    # last NT numbers: the aligned left digit for the template matcher

    def fn(img, crop=0.15):
        return np.concatenate([np.asarray(p(img, crop=crop), np.float32).ravel() for p in parts])
    return fn


def stage1_fn(cfg):
    r = cfg["s1_recipe"]
    if "fn" in r:                                    # a named function, e.g. exploration.codex_s1.ring_aligned
        import importlib
        mod, name = r["fn"].rsplit(".", 1)
        return getattr(importlib.import_module(mod), name)
    return F.build(r)


def rows_for(cfg):
    """X1 for every training row (train.training_rows order: originals, copies, 12% crops, 18% crops);
    stage-2 features only where they are used: X2P for the Speed 20/30 rows (same order), X2O for the originals."""
    images, y, groups, _ = E.photos()
    src, extra, _ = E.copies()
    f1, f2 = stage1_fn(cfg), stage2_fn(cfg)
    po, pe = np.flatnonzero(np.isin(y, PAIR)), np.flatnonzero(np.isin(y[src], PAIR))
    X1 = [ext(f1, images), ext(f1, extra)]
    X2O = ext(f2, images)
    X2P = [X2O[po], ext(f2, [extra[j] for j in pe])]
    Y, G = [y, y[src]], [groups, groups[src]]
    for c in MULTI_CROPS:
        X1.append(ext(functools.partial(f1, crop=c), images))
        X2P.append(ext(functools.partial(f2, crop=c), [images[i] for i in po]))
        Y.append(y); G.append(groups)
    Y, G = np.concatenate(Y), np.concatenate(G)
    P = np.flatnonzero(np.isin(Y, PAIR))
    X2P = np.vstack(X2P)
    assert len(P) == len(X2P)
    return np.vstack(X1), X2P, P, X2O, Y, G, f1, f2


CONFIGS = json.loads((HERE / "configs.json").read_text()) if (HERE / "configs.json").exists() else {}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("name")
    ap.add_argument("--tests", action="store_true")
    a = ap.parse_args()
    cfg = CONFIGS[a.name]
    out = OUT / f"{a.name}.json"
    t0 = time.time()
    images, y, groups, names = E.photos()
    n = len(y)
    X1, X2P, P, X2O, Y, G, f1, f2 = rows_for(cfg)
    E.log(f"{a.name}: rows {X1.shape} / pair {X2P.shape} ({time.time() - t0:.0f}s)")
    rep = C.load_results(out) or {"config": cfg, "splits": {}, "tests": {}, "feature_seconds": time.time() - t0}

    def fit_on(tracks):
        r = np.isin(G, list(tracks)); o = np.isin(groups, list(tracks))
        rp = r[P]                                          # which pair rows are in this training part
        pidx = np.searchsorted(np.flatnonzero(r), P[rp])   # their positions inside the training part
        return fit_model(cfg, X1[r], Y[r], G[r], y[o], groups[o], X2P[rp], pidx)

    for sid, sp in E.split_by_id(SPLITS).items():
        if sid in rep["splits"]:
            continue
        ts = time.time()
        fop = E.fold_of_photo(sp, groups)
        pred = np.full(n, -1)
        for k in range(1, 6):
            val = fop == k
            m = fit_on([t for t, f in sp["fold_of_track"].items() if f != k])
            pred[val] = m.predict(X1[:n][val], X2O[val])
        rep["splits"][sid] = {"fold_pred": pred.tolist(), "fold_of_photo": fop.tolist(), "seconds": time.time() - ts}
        C.save_results(out, rep)
        pm = fop > 0
        E.log(f"[{sid}] folds {int(np.sum(pred[pm] != y[pm]))} wrong ({time.time() - ts:.0f}s)")
    if a.tests:
        outside = {}
        for kind in ("clean", "damaged"):
            files, oy, _ = C.outside_files(kind)
            ims = [decode_image(p.read_bytes()) for p in files]
            tq = time.time()
            outside[kind] = (ext(f1, ims), ext(f2, ims), oy)
            rep[f"feature_seconds_per_photo_{kind}"] = (time.time() - tq) / len(ims)   # 8 threads
        for sid, sp in E.split_by_id(SPLITS).items():
            if sid in rep["tests"]:
                continue
            ts = time.time()
            test = set(sp["test_tracks"])
            m = fit_on(sorted(set(groups) - test))
            tf = time.time() - ts
            te = np.isin(groups, list(test))
            tp = np.full(n, -1)
            tq = time.time()
            tp[te] = m.predict(X1[:n][te], X2O[te])
            r = {"test_pred": tp.tolist(), "fit_seconds": tf}
            for kind, (o1, o2, oy) in outside.items():
                r[f"outside_{kind}"] = m.predict(o1, o2).tolist()
            r["predict_seconds_per_photo"] = (time.time() - tq) / (te.sum() + 4500)
            import io, joblib
            buf = io.BytesIO(); joblib.dump(m, buf, compress=("xz", 9)); r["model_bytes"] = buf.tell()
            rep["tests"][sid] = r
            C.save_results(out, rep)
            E.log(f"[{sid}] test {int(np.sum(tp[te] != y[te]))} wrong, outside clean "
                  f"{np.mean(np.array(r['outside_clean']) == outside['clean'][2]):.4f}, damaged "
                  f"{np.mean(np.array(r['outside_damaged']) == outside['damaged'][2]):.4f} ({time.time() - ts:.0f}s)")
    rep["elapsed"] = time.time() - t0
    C.save_results(out, rep)


if __name__ == "__main__":
    main()
