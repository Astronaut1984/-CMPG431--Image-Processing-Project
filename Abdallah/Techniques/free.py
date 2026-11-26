"""
free.py - the FREE model search: every model family with its own features, preparation and tuning grid.

    py -3.13 -m Techniques.free <jobs.json>            (from Abdallah/)

A job = {"task": "s1"|"pair", "fs": feature-set name, "family": ..., "params": {...}, "folds": "tune"|"all",
         "mode": "cv" (default) | "inner" | "both" | "tests"}
  s1   = 5-class judge, trained on the original photos of the training folds.
  pair = Speed 20 vs 30 judge, trained on the true 20/30 originals of the training folds + their training copies
         (Speed 20 jitter x10, one defect copy), scored on the true 20/30 photos of the held-out fold.
  tune = fold 1 of each of the 5 splits (5 fits); all = all 25 folds.
  "policy" (training rows): "A" = originals + train.py copies (Speed 20 jitter x10, one defect copy) + 12%/18% crop copies;
  "B" = A without the Speed 20 jitter; "O" = originals only. Copies always follow their source sign.
Each result (results/free/<hash>.json) keeps every held-out photo's answer AND its scores (probabilities or
margins), so votes between models can be computed later without refitting.
"inner" adds honest inner out-of-fold scores (results/free_inner/) for fitting votes and combiners inside each training part.
"tests" (only for the frozen finalists) fits on all non-test signs of each split and scores its test + the outside test.
"""
import hashlib
import json
import os
import pathlib
import sys
import time

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
from exploration import common as E  # noqa: E402  (thread limits, data, splits)
import numpy as np  # noqa: E402
from joblib import Parallel, delayed  # noqa: E402

from Techniques import fsets  # noqa: E402
from Techniques.screen import SPLITS  # noqa: E402

OUT = HERE / "results" / "free"
OUT.mkdir(parents=True, exist_ok=True)


# ----------------------------------------------------------------------------- result files (gzip-compressed JSON)
def _gz(p):
    p = pathlib.Path(p)
    return p if p.name.endswith(".gz") else p.with_name(p.name + ".gz")


def jexists(p):
    """A result file <name>.json exists as plain JSON or as <name>.json.gz (results are stored compressed to save disk)."""
    p = pathlib.Path(p)
    return p.exists() or _gz(p).exists()


def jload(p):
    import gzip
    p = pathlib.Path(p)
    if p.exists() and not p.name.endswith(".gz"):
        return json.loads(p.read_text())
    with gzip.open(_gz(p), "rt", encoding="utf-8") as f:
        return json.load(f)


def jsave(p, obj):
    import gzip
    with gzip.open(_gz(p), "wt", encoding="utf-8", compresslevel=6) as f:
        json.dump(obj, f)


def jglob(d):
    """Every result file in folder d (plain or compressed)."""
    d = pathlib.Path(d)
    return list(d.glob("*.json")) + list(d.glob("*.json.gz"))


# ----------------------------------------------------------------------------- preparation steps
def _l1blocks(X, sizes):
    out, a = [], 0
    for n in sizes:
        b = np.abs(X[:, a:a + n]); out.append(b / (b.sum(1, keepdims=True) + 1e-9)); a += n
    return np.hstack(out + [X[:, a:]]).astype(np.float32)

class Prep:
    """A list of steps, fitted on the training rows only:
    "sqrt" signed square root | "l2" row L2-normalise | "std" standardise | "pca:k" | "pcaw:k" (whitened)
    | "lda" shrinkage-LDA projection (to 4 dims for s1, 1 for pair) | "kbest:k" ANOVA top-k | "minmax"."""

    def __init__(self, steps):
        self.steps = steps

    def fit_transform(self, X, y):
        from sklearn.decomposition import PCA
        from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
        from sklearn.feature_selection import SelectKBest, f_classif
        from sklearn.preprocessing import MinMaxScaler, StandardScaler
        self.fitted = []
        for s in self.steps:
            name, _, arg = s.partition(":")
            if name == "sqrt":
                X = np.sign(X) * np.sqrt(np.abs(X)); self.fitted.append(("sqrt", None))
            elif name == "l2":
                X = X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-6); self.fitted.append(("l2", None))
            elif name == "l1blocks":                       # L1-normalise each descriptor block (non-negative features)
                self.fitted.append(("l1blocks", fsets.BLOCKS[arg])); X = _l1blocks(X, fsets.BLOCKS[arg])
            elif name == "chi2":                           # additive chi-squared feature map (histogram similarity)
                from sklearn.kernel_approximation import AdditiveChi2Sampler
                m = AdditiveChi2Sampler(sample_steps=int(arg)); X = m.fit_transform(np.maximum(X, 0)); self.fitted.append(("chi2", m))
            else:
                if name == "std":
                    m = StandardScaler()
                elif name == "minmax":
                    m = MinMaxScaler()
                elif name in ("pca", "pcaw"):
                    m = PCA(min(int(arg), X.shape[1], X.shape[0] - 1), whiten=name == "pcaw", svd_solver="randomized", random_state=0)
                elif name == "lda":
                    m = LinearDiscriminantAnalysis(solver="eigen", shrinkage="auto")
                elif name == "kbest":
                    m = SelectKBest(f_classif, k=min(int(arg), X.shape[1]))
                else:
                    raise ValueError(s)
                with E.BLAS_LOCK:
                    X = m.fit_transform(X, y)
                self.fitted.append((name, m))
            X = np.asarray(X, np.float32)
        return X

    def transform(self, X):
        for name, m in self.fitted:
            if name == "sqrt":
                X = np.sign(X) * np.sqrt(np.abs(X))
            elif name == "l2":
                X = X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-6)
            elif name == "l1blocks":
                X = _l1blocks(X, m)
            elif name == "chi2":
                X = m.transform(np.maximum(X, 0))
            else:
                with E.BLAS_LOCK:
                    X = m.transform(X)
            X = np.asarray(X, np.float32)
        return X


# ----------------------------------------------------------------------------- model families
class MDA:
    """Mixture discriminant analysis: a Gaussian mixture of k components per class (QDA with several bumps per
    class), reg added to every covariance diagonal; use on standardised low-dimensional inputs (SP prep)."""

    def __init__(self, k=2, reg=0.1, cov="full", priors=None):
        self.k, self.reg, self.cov, self.priors = k, reg, cov, priors

    def fit(self, X, y):
        from sklearn.mixture import GaussianMixture
        self.classes_ = np.unique(y)
        with E.BLAS_LOCK:
            self.g = [GaussianMixture(self.k, covariance_type=self.cov, reg_covar=self.reg, random_state=0, max_iter=200).fit(X[y == c])
                      for c in self.classes_]
        pr = self.priors if self.priors is not None else np.array([np.mean(y == c) for c in self.classes_])
        self.lp = np.log(pr)
        return self

    def _ll(self, X):
        return np.column_stack([g.score_samples(X) for g in self.g]) + self.lp

    def predict_proba(self, X):
        L = self._ll(X)
        P = np.exp(L - L.max(1, keepdims=True))
        return P / P.sum(1, keepdims=True)

    def predict_log_proba(self, X):
        L = self._ll(X)
        m = L.max(1, keepdims=True)
        return L - (m + np.log(np.exp(L - m).sum(1, keepdims=True)))

    def predict(self, X):
        return self.classes_[self._ll(X).argmax(1)]


def make(family, p, priors=None):
    """family + params -> unfitted classifier. Every family takes its own parameter names."""
    from sklearn import ensemble as EN, linear_model as LM, neighbors as NB, svm as SV
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis, QuadraticDiscriminantAnalysis
    from sklearn.naive_bayes import GaussianNB
    from sklearn.neural_network import MLPClassifier
    cw = p.get("class_weight", "balanced")
    if family == "logreg":
        return LM.LogisticRegression(C=p["C"], class_weight=cw, max_iter=p.get("max_iter", 4000),
                                     l1_ratio=p.get("l1_ratio", 0.0), solver=p.get("solver", "lbfgs"))
    if family == "linsvm":
        return SV.LinearSVC(C=p["C"], class_weight=cw, max_iter=p.get("max_iter", 5000), dual=False)
    if family == "svm":
        return SV.SVC(C=p["C"], kernel=p.get("kernel", "rbf"), gamma=p.get("gamma", "scale"), degree=p.get("degree", 3),
                      coef0=p.get("coef0", 0.0), class_weight=cw, cache_size=300)
    if family == "knn":
        return NB.KNeighborsClassifier(p["k"], weights=p.get("weights", "distance"), metric=p.get("metric", "minkowski"), p=p.get("p", 2))
    if family == "lda":
        return LinearDiscriminantAnalysis(solver=p.get("solver", "lsqr"), shrinkage=p.get("shrinkage", "auto"), priors=priors)
    if family == "qda":
        return QuadraticDiscriminantAnalysis(reg_param=p["reg"], priors=priors)
    if family == "gnb":
        return GaussianNB(var_smoothing=p.get("var_smoothing", 1e-9), priors=priors)
    if family in ("rf", "et"):
        cls = EN.RandomForestClassifier if family == "rf" else EN.ExtraTreesClassifier
        return cls(p.get("n", 500), max_features=p.get("max_features", "sqrt"), min_samples_leaf=p.get("leaf", 1),
                   max_depth=p.get("depth"), class_weight=p.get("class_weight", "balanced_subsample"),
                   bootstrap=p.get("bootstrap", family == "rf"), n_jobs=8, random_state=0)
    if family == "hgb":
        return EN.HistGradientBoostingClassifier(learning_rate=p.get("lr", 0.1), max_iter=p.get("iters", 300),
                                                 max_leaf_nodes=p.get("leaves", 31), min_samples_leaf=p.get("min_leaf", 20),
                                                 l2_regularization=p.get("l2", 0.0), max_features=p.get("max_features", 1.0),
                                                 max_bins=p.get("bins", 255), class_weight=cw, early_stopping=False, random_state=0)
    if family == "cat":
        from catboost import CatBoostClassifier
        kw = dict(iterations=p.get("iters", 1000), depth=p.get("depth", 6), learning_rate=p.get("lr", 0.1), l2_leaf_reg=p.get("l2", 3),
                  random_seed=0, verbose=0)
        if p.get("weights", "SqrtBalanced"):
            kw["auto_class_weights"] = p.get("weights", "SqrtBalanced")
        if p.get("subsample"):
            kw.update(bootstrap_type="Bernoulli", subsample=p["subsample"])
        if p.get("gpu", True):
            kw.update(task_type="GPU", devices="0", gpu_ram_part=p.get("gpu_ram", 0.85), border_count=p.get("borders", 128))
        else:
            kw.update(thread_count=8, rsm=p.get("rsm", 1.0))
        return CatBoostClassifier(**kw)
    if family == "mda":
        return MDA(p.get("k", 2), p.get("reg", 0.1), p.get("cov", "full"), priors)
    if family == "mlp":
        return MLPClassifier(tuple(p["hidden"]), alpha=p.get("alpha", 1e-4), learning_rate_init=p.get("lr", 1e-3),
                             max_iter=p.get("max_iter", 250), batch_size=p.get("batch", 128), early_stopping=False, random_state=p.get("seed", 0))
    raise ValueError(family)


def scores_of(m, Z, family):
    """Per-class scores for voting (Codex round-2 review):
    - models with probabilities: natural-log probabilities ("logproba"; full resolution near 0 and 1, unlike rounded p);
    - margin models: decision values ("margin"); a 5-class RBF SVM also gets a 6th column = its own two-class
      Speed 20 vs 30 SVM margin (the OVO (0, 1) machine, positive = Speed 20, as pipeline/classifier.pair_score)
      -> kind "margin+pair"."""
    if hasattr(m, "predict_proba") and family not in ("svm", "linsvm"):
        if hasattr(m, "predict_log_proba"):
            L = np.asarray(m.predict_log_proba(Z), np.float64)
        else:
            L = np.log(np.clip(np.asarray(m.predict_proba(Z), np.float64), 1e-300, None))
        return np.maximum(L, -700).astype(np.float32), "logproba"
    s = np.asarray(m.decision_function(Z), np.float32)
    if s.ndim == 1:
        return s[:, None], "margin"
    if family == "svm" and len(m.classes_) > 2 and list(m.classes_[:2]) == [0, 1]:
        old = m.decision_function_shape
        m.decision_function_shape = "ovo"
        try:
            pm = np.asarray(m.decision_function(Z), np.float32)[:, :1]
        finally:
            m.decision_function_shape = old
        return np.hstack([s, pm]), "margin+pair"
    return s, "margin"


class Tmpl:
    """Occlusion-tolerant left-digit template matcher (research/exp_digit_templates), one template per training sign.
    Needs the 'ink' feature set and originals only (policy O). Positive score = closer to a Speed 30 template."""

    def fit(self, X, y, g):
        from research.exp_digit_templates import TemplateMatcher
        self.m = TemplateMatcher(np.asarray(X, np.float32), y, g)
        return self

    def decision_function(self, X):
        return self.m.decision_function(np.asarray(X, np.float32))

    def predict(self, X):
        return (self.decision_function(X) > 0).astype(int)


def fit_predict(job, Xtr, ytr, Xva, y_orig, gtr=None, cache_key=None):
    """y_orig = labels of the ORIGINAL training photos (for 'orig' priors: copies distort class frequencies).
    Xva may be a list of matrices (several photo sets scored by the same fitted model).
    cache_key (group runs): the fitted preparation is reused by the next setting with the same key and steps."""
    prep, Ztr = _prepared(job.get("prep", []), Xtr, ytr, cache_key)
    p = job.get("params", {})
    classes = np.unique(ytr)
    priors = None
    if p.get("priors") == "equal":
        priors = np.full(len(classes), 1 / len(classes))
    elif p.get("priors") == "orig":
        priors = np.array([np.mean(y_orig == c) for c in classes])
    t = time.time()
    if job["family"] == "tmpl":
        m = Tmpl().fit(Ztr, ytr, gtr)
    else:
        m = make(job["family"], p, priors)
        if job["family"] == "svm" and "gmult" in p:
            m.set_params(gamma=p["gmult"] / (Ztr.shape[1] * Ztr.var()))
        m.fit(Ztr, ytr)
    fit_s = time.time() - t
    outs, kind = [], None
    for X in (Xva if isinstance(Xva, list) else [Xva]):
        Zva = prep.transform(X)
        pred = np.asarray(m.predict(Zva)).ravel().astype(int)
        if job["family"] == "tmpl":
            sc, kind = np.asarray(m.decision_function(Zva), np.float32)[:, None], "margin"
        else:
            sc, kind = scores_of(m, Zva, job["family"])
        outs.append((pred, sc))
    if not isinstance(Xva, list):
        return outs[0][0], outs[0][1], kind, fit_s
    return outs, kind, fit_s


def tag(job):
    key = {k: job[k] for k in ("task", "fs", "family", "params", "prep", "folds", "policy") if k in job}
    return hashlib.md5(json.dumps(key, sort_keys=True).encode()).hexdigest()[:12]


_FEAT = {}


def _ext(fn, ims, **kw):
    return np.stack(Parallel(8, backend="threading")(delayed(fn)(im, **kw) for im in ims)).astype(np.float32)


def features(fs, task):
    """Feature rows of one set, kept in memory (one set at a time):
    idx/X = originals (all photos for s1, true 20/30 for pair); XC/csrc/ckind = train.py copies of those photos;
    XK/ksrc = their 12% and 18% crop copies."""
    key = (fs, task)
    if key not in _FEAT:
        _FEAT.clear()
        t = time.time()
        images, y, _, _ = E.photos()
        src, extra, kind = E.copies()
        fn = fsets.get(fs)
        idx = np.arange(len(y)) if task == "s1" else np.flatnonzero(np.isin(y, E.PAIR))
        ce = np.flatnonzero(np.isin(src, idx))
        X = _ext(fn, [images[i] for i in idx])
        XC = _ext(fn, [extra[j] for j in ce])
        XK = np.vstack([_ext(fn, [images[i] for i in idx], crop=c) for c in (0.12, 0.18)])
        _FEAT[key] = dict(idx=idx, X=X, XC=XC, csrc=src[ce], ckind=kind[ce], XK=XK, ksrc=np.concatenate([idx, idx]), fn=fn)
        E.log(f"features {fs} ({task}): {X.shape[1]} numbers, {len(X) + len(XC) + len(XK)} rows, {time.time() - t:.0f}s")
    return _FEAT[key]


def train_rows(D, rows, pol, y, groups):
    """Training matrix for the originals at positions `rows` of D["X"], plus their copies by policy (+ labels, signs)."""
    idx = D["idx"]
    trg = groups[idx][rows]
    parts, labs, grps = [D["X"][rows]], [y[idx][rows]], [trg]
    if pol in ("A", "B"):
        c = np.isin(groups[D["csrc"]], trg) & ((D["ckind"] != "rare") if pol == "B" else True)
        k_ = np.isin(groups[D["ksrc"]], trg)
        parts += [D["XC"][c], D["XK"][k_]]
        labs += [y[D["csrc"]][c], y[D["ksrc"]][k_]]
        grps += [groups[D["csrc"]][c], groups[D["ksrc"]][k_]]
    return np.vstack(parts), np.concatenate(labs), np.concatenate(grps)


def _folds(job):
    return [1] if job.get("folds", "tune") == "tune" else [1, 2, 3, 4, 5]


_PC = {}


def _prepared(steps, Xtr, ytr, key):
    """Fitted preparation for this training part, reused by consecutive settings with the same steps (fold-major
    group runs). Deterministic (randomized PCA has a fixed seed), so a reused result equals a fresh one."""
    k = (key, json.dumps(steps))
    if key is None or _PC.get("k") != k:
        _PC.clear()
        prep = Prep(steps)
        Ztr = prep.fit_transform(Xtr, ytr)
        if key is None:
            return prep, Ztr
        _PC.update(k=k, prep=prep, Ztr=Ztr)
    return _PC["prep"], _PC["Ztr"]


def group_key(job):
    """Settings that can share one pass over the folds: same judge, features, training policy and folds."""
    return json.dumps({k: job.get(k) for k in ("task", "fs", "policy", "folds")}, sort_keys=True)


def run(job):
    return run_group([job])[0]


def run_group(jobs):
    """Outer grouped CV for several settings sharing task, features, policy and folds: per held-out fold the training
    matrix is built once and each distinct preparation (scaling, PCA, ...) is fitted once; every setting is then fitted
    and scores the held-out fold's originals. One results/free/<tag>.json per setting, identical to a single run."""
    outs = [OUT / f"{tag(j)}.json" for j in jobs]
    todo = [j for j, o in zip(jobs, outs) if not jexists(o)]
    if todo:
        assert len({group_key(j) for j in todo}) == 1
        todo.sort(key=lambda j: json.dumps(j.get("prep", [])))
        t0 = time.time()
        _, y, groups, _ = E.photos()
        D = features(todo[0]["fs"], todo[0]["task"])
        idx, X = D["idx"], D["X"]
        pol = todo[0].get("policy", "A")
        R = [{**j, "dims": int(X.shape[1]), "splits": {}, "fit_seconds": 0.0, "group_size": len(todo)} for j in todo]
        for sid, sp in E.split_by_id(SPLITS).items():
            fop = E.fold_of_photo(sp, groups)[idx]
            for k in _folds(todo[0]):
                tr, va = np.flatnonzero((fop > 0) & (fop != k)), np.flatnonzero(fop == k)
                Xtr, ytr, gtr = train_rows(D, tr, pol, y, groups)
                for j, res in zip(todo, R):
                    pred, sc, kind, fs_ = fit_predict(j, Xtr, ytr, X[va], y[idx][tr], gtr, cache_key=(sid, k))
                    res["fit_seconds"] += fs_
                    res["score_kind"] = kind
                    yt = y[idx][va]
                    wrong = pred != yt
                    swap = np.isin(yt, E.PAIR) & np.isin(pred, E.PAIR)
                    res["splits"][f"{sid}/{k}"] = {"photos": idx[va].tolist(), "pred": pred.tolist(), "scores": np.round(sc, 4).tolist(),
                                                   "errors": int(wrong.sum()), "outside_pair": int((wrong & ~swap).sum())}
                del Xtr
                _PC.clear()
        for j, res in zip(todo, R):
            res["errors"] = sum(v["errors"] for v in res["splits"].values())
            res["outside_pair"] = sum(v["outside_pair"] for v in res["splits"].values())
            res["seconds"] = (time.time() - t0) / len(todo)          # share of the group's wall time
            jsave(OUT / f"{tag(j)}.json", res)
            E.log(f"{j['task']} {j['fs']} {j['family']} {j.get('prep')} {j.get('params')} [{j.get('folds', 'tune')}]: "
                  f"errors {res['errors']}, outside pair {res['outside_pair']} (fit {res['fit_seconds']:.0f}s; group of {len(todo)})")
    return [jload(o) for o in outs]


INNER = HERE / "results" / "free_inner"


def oof(job, n=3):
    return oof_group([job], n)[0]


def oof_group(jobs, n=3):
    """Honest inner scores for votes / combiners: inside each outer training part, grouped stratified n-fold
    out-of-fold scores of the training ORIGINALS (models refitted on inner-training signs + their copies).
    The partition depends only on the outer training photos and their labels, so every member of the same task
    shares it. Saved to results/free_inner/<tag>_i<n>.json. Settings of one group share each fitted preparation."""
    from sklearn.model_selection import StratifiedGroupKFold
    INNER.mkdir(parents=True, exist_ok=True)
    outs = [INNER / f"{tag(j)}_i{n}.json" for j in jobs]
    todo = [j for j, o in zip(jobs, outs) if not jexists(o)]
    if todo:
        assert len({group_key(j) for j in todo}) == 1
        todo.sort(key=lambda j: json.dumps(j.get("prep", [])))
        t0 = time.time()
        _, y, groups, _ = E.photos()
        D = features(todo[0]["fs"], todo[0]["task"])
        idx, X = D["idx"], D["X"]
        pol = todo[0].get("policy", "A")
        R = [{**j, "inner": n, "splits": {}} for j in todo]
        for sid, sp in E.split_by_id(SPLITS).items():
            fop = E.fold_of_photo(sp, groups)[idx]
            for k in _folds(todo[0]):
                tr = np.flatnonzero((fop > 0) & (fop != k))
                acc = [([], []) for _ in todo]
                for ia, (a, b) in enumerate(StratifiedGroupKFold(n, shuffle=True, random_state=0).split(tr, y[idx][tr], groups[idx][tr])):
                    Xtr, ytr, gtr = train_rows(D, tr[a], pol, y, groups)
                    for j, res, (ph, scs) in zip(todo, R, acc):
                        _, sc, kind, _ = fit_predict(j, Xtr, ytr, X[tr[b]], y[idx][tr[a]], gtr, cache_key=(sid, k, ia))
                        res["score_kind"] = kind
                        ph += idx[tr[b]].tolist()
                        scs += np.round(sc, 4).tolist()
                    del Xtr
                    _PC.clear()
                for res, (ph, scs) in zip(R, acc):
                    res["splits"][f"{sid}/{k}"] = {"photos": ph, "scores": scs}
        for j, res in zip(todo, R):
            res["seconds"] = (time.time() - t0) / len(todo)
            jsave(INNER / f"{tag(j)}_i{n}.json", res)
            E.log(f"inner {j['task']} {j['fs']} {j['family']} {j.get('prep')} {j.get('params')} "
                  f"[{j.get('folds', 'tune')}] (group of {len(todo)})")
    return [jload(o) for o in outs]


TESTS = HERE / "results" / "free_tests"
_OUTSIDE = {}


def outside_images():
    if not _OUTSIDE:
        from comparison import common as C
        from pipeline.images import decode_image
        for kind in ("clean", "damaged"):
            files, oy, _ = C.outside_files(kind)
            _OUTSIDE[kind] = ([decode_image(p.read_bytes()) for p in files], oy)
    return _OUTSIDE


def tests(job, n=3):
    """Once, after the choice is frozen: per split, fit on ALL non-test signs and score every test photo and both
    outside sets (all photos, also for the pair judge: the pipeline decides which ones reach it). Also the inner
    out-of-fold scores of the training originals, for the vote / combiner fitted on the same training part."""
    from sklearn.model_selection import StratifiedGroupKFold
    TESTS.mkdir(parents=True, exist_ok=True)
    out = TESTS / f"{tag(job)}_i{n}.json"
    if jexists(out):
        return jload(out)
    t0 = time.time()
    images, y, groups, _ = E.photos()
    D = features(job["fs"], job["task"])
    idx, X = D["idx"], D["X"]
    pol = job.get("policy", "A")
    tq = time.time()
    OX = {k: _ext(D["fn"], ims) for k, (ims, _) in outside_images().items()}
    res = {**job, "inner": n, "splits": {}, "feature_seconds_per_outside_photo": (time.time() - tq) / 4500}
    kind = None
    for sid, sp in E.split_by_id(SPLITS).items():
        fop = E.fold_of_photo(sp, groups)
        te = np.flatnonzero(fop == 0)
        tr = np.flatnonzero(fop[idx] > 0)
        XT = _ext(D["fn"], [images[i] for i in te])                   # every test photo, also outside the pair
        Xtr, ytr, gtr = train_rows(D, tr, pol, y, groups)
        ts = time.time()
        outs, kind, fs_ = fit_predict(job, Xtr, ytr, [XT, OX["clean"], OX["damaged"]], y[idx][tr], gtr)
        del Xtr
        r = {"fit_seconds": fs_, "seconds_with_predict": time.time() - ts, "test_photos": te.tolist()}
        for name, (pred, sc) in zip(("test", "outside_clean", "outside_damaged"), outs):
            r[name] = {"pred": pred.tolist(), "scores": np.round(sc, 4).tolist()}
        photos, scores = [], []
        for a, b in StratifiedGroupKFold(n, shuffle=True, random_state=0).split(tr, y[idx][tr], groups[idx][tr]):
            Xi, yi, gi = train_rows(D, tr[a], pol, y, groups)
            _, sc, _, _ = fit_predict(job, Xi, yi, X[tr[b]], y[idx][tr[a]], gi)
            del Xi
            photos += idx[tr[b]].tolist()
            scores += np.round(sc, 4).tolist()
        r["inner"] = {"photos": photos, "scores": scores}
        res["splits"][sid] = r
        E.log(f"tests [{sid}] {job['task']} {job['fs']} {job['family']} ({time.time() - ts:.0f}s)")
    res["score_kind"] = kind
    res["seconds"] = time.time() - t0
    jsave(out, res)
    return res


def main():
    """Jobs run one feature set at a time; settings sharing judge, features, policy and folds run as one group
    (one pass over the folds; see run_group). A failing group is retried setting by setting."""
    import itertools
    jobs = json.loads(pathlib.Path(sys.argv[1]).read_text())
    jobs.sort(key=lambda j: (j["task"], j["fs"], group_key(j)))
    for _, grp in itertools.groupby(jobs, key=lambda j: (j["task"], j["fs"], group_key(j))):
        grp = list(grp)
        for mode in ("cv", "inner", "tests"):
            sel = [j for j in grp if j.get("mode", "cv") in ((mode, "both") if mode != "tests" else ("tests",))]
            if not sel:
                continue
            E.wait_for_memory(1.5)
            try:
                if mode == "cv":
                    run_group(sel)
                elif mode == "inner":
                    oof_group(sel, sel[0].get("inner", 3))
                else:
                    for j in sel:
                        tests(j, j.get("inner", 3))
            except Exception as e:
                E.log(f"FAILED group of {len(sel)} ({mode}): {type(e).__name__}: {e}; retrying one by one")
                for j in sel:
                    try:
                        (run if mode == "cv" else (lambda j: oof(j, j.get("inner", 3))) if mode == "inner" else (lambda j: tests(j, j.get("inner", 3))))(j)
                    except Exception as e2:                   # one bad setting must not stop the queue
                        _PC.clear()
                        E.log(f"FAILED {j}: {type(e2).__name__}: {e2}")


if __name__ == "__main__":
    main()
