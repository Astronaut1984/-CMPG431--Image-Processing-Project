"""
screen.py - fold-only screening on the 5 chosen splits (seed 20261122, see SPLITS.md).

Stage-1 screen ("s1"): 5-class model on originals (+ optional train copies) of the 4 training folds,
predicts the 5th fold. Scores: total mistakes and mistakes outside the 20/30 pair.
Pair screen ("pair"): 20-vs-30 model on true Speed 20/30 photos only; scores pair mistakes.
One PCA per (feature, split, fold) is shared by every classifier tried on it.
Test photos of each split are never touched here.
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
from exploration import common as E  # noqa: E402  (sets thread limits)
import numpy as np  # noqa: E402

SPLITS = ['ali_08', 'locked_s2', 'new04_s0', 'new06_s0', 'new08_s0']
OUT = HERE / "results" / "screen"
OUT.mkdir(parents=True, exist_ok=True)


def model(spec):
    from sklearn.svm import SVC, LinearSVC
    from sklearn.linear_model import LogisticRegression
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
    from sklearn.neural_network import MLPClassifier
    t = spec[0]
    if t == "svm":            # ("svm", k, C, gamma_mult, kernel)
        return SVC(C=spec[2], kernel=spec[4], gamma="scale", class_weight="balanced", cache_size=200), spec[3]
    if t == "linsvm":
        return LinearSVC(C=spec[2], class_weight="balanced", max_iter=5000), None
    if t == "logreg":
        return LogisticRegression(C=spec[2], class_weight="balanced", max_iter=3000), None
    if t == "knn":
        return KNeighborsClassifier(spec[2], weights=spec[3]), None
    if t in ("rf", "et"):     # ("rf"|"et", k, trees, max_features[, min_samples_leaf])
        cls = RandomForestClassifier if t == "rf" else ExtraTreesClassifier
        leaf = spec[4] if len(spec) > 4 else 1
        return cls(spec[2], max_features=spec[3], min_samples_leaf=leaf, class_weight="balanced_subsample",
                   n_jobs=8, random_state=0), None
    if t == "mlp":
        return MLPClassifier(spec[2], alpha=spec[3], max_iter=400, early_stopping=False, random_state=0), None
    if t == "cat":            # ("cat", k, iterations, depth, rate[, {"gpu": True, "l2": 3, "weights": "Balanced"}])
        from catboost import CatBoostClassifier
        x = spec[5] if len(spec) > 5 else {}
        kw = dict(iterations=spec[2], depth=spec[3], learning_rate=spec[4], auto_class_weights=x.get("weights", "SqrtBalanced"),
                  l2_leaf_reg=x.get("l2", 3), verbose=0, random_seed=0)
        if x.get("gpu"):
            kw.update(task_type="GPU", devices="0", gpu_ram_part=0.5, border_count=x.get("borders", 128))
        else:
            kw.update(thread_count=6)
        return CatBoostClassifier(**kw), None
    if t == "hgb":            # ("hgb", k, rate, max_iter, max_leaf_nodes, l2)
        from sklearn.ensemble import HistGradientBoostingClassifier
        return HistGradientBoostingClassifier(learning_rate=spec[2], max_iter=spec[3], max_leaf_nodes=spec[4], l2_regularization=spec[5],
                                              class_weight="balanced", early_stopping=False, random_state=0), None
    raise ValueError(t)


def fit_predict(spec, Ztr, ytr, Zva):
    k = spec[1]
    A, B = (Ztr, Zva) if k is None else (Ztr[:, :k], Zva[:, :k])
    if spec[0] == "lda_knn":                      # ("lda_knn", k, n_neighbors)
        from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
        from sklearn.neighbors import KNeighborsClassifier
        lda = LinearDiscriminantAnalysis(solver="eigen", shrinkage="auto").fit(A, ytr)
        return KNeighborsClassifier(spec[2]).fit(lda.transform(A), ytr).predict(lda.transform(B))
    if spec[0] == "lda":
        from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
        return LinearDiscriminantAnalysis(solver="eigen", shrinkage=spec[2]).fit(A, ytr).predict(B)
    m, gm = model(spec)
    if spec[0] in ("logreg", "linsvm", "knn", "mlp"):
        sd = A.std(0) + 1e-6
        A, B = A / sd, B / sd
    if gm is not None:
        m.set_params(gamma=gm / (A.shape[1] * A.var()))
    m.fit(A, ytr)
    return np.asarray(m.predict(B)).ravel().astype(int)


def tag(kind, rec, spec, copies):
    s = json.dumps([kind, rec, spec, copies], sort_keys=True, default=str)
    return hashlib.md5(s.encode()).hexdigest()[:12]


def run(kind, rec, specs, copies=False, name="", kmax=384, feature_fn=None):
    """Evaluate all classifier specs on one feature recipe; skips specs already stored."""
    from Techniques import feats as FE
    todo = [s for s in specs if not (OUT / f"{tag(kind, rec, s, copies)}.json").exists()]
    if not todo:
        return
    t0 = time.time()
    images, y, groups, _ = E.photos()
    fn = feature_fn or FE.build(rec)
    pair = kind == "pair"
    keep = np.isin(y, E.PAIR) if pair else np.ones(len(y), bool)
    idx = np.flatnonzero(keep)
    from joblib import Parallel, delayed
    X = np.stack(Parallel(8, backend="threading")(delayed(fn)(images[i]) for i in idx)).astype(np.float32)
    if copies:
        src, extra, _ = E.copies()
        ce = np.flatnonzero(np.isin(y[src], E.PAIR)) if pair else np.arange(len(src))
        XC = np.stack(Parallel(8, backend="threading")(delayed(fn)(extra[j]) for j in ce)).astype(np.float32)
        csrc = src[ce]
    t_feat = time.time() - t0
    preds = {i: {} for i in range(len(todo))}          # keyed by position: specs may hold a dict
    for sid, sp in E.split_by_id(SPLITS).items():
        fop = E.fold_of_photo(sp, groups)[idx]
        for k in range(1, 6):
            tr, va = np.flatnonzero((fop > 0) & (fop != k)), np.flatnonzero(fop == k)
            Xtr, ytr = X[tr], y[idx][tr]
            if copies:
                ctr = np.isin(groups[csrc], groups[idx][tr])
                Xtr, ytr = np.vstack([Xtr, XC[ctr]]), np.concatenate([ytr, y[csrc][ctr]])
            p = E.LeanPCA(min(kmax, X.shape[1])).fit(Xtr, np.arange(len(Xtr)))
            Ztr, Zva = p.transform(Xtr), p.transform(X[va])
            raw = any(s[1] == "raw" for s in todo)
            if raw:
                mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
            for s in todo:
                if s[1] == "raw":
                    pr = fit_predict(tuple([s[0], None] + list(s[2:])), (Xtr - mu) / sd, ytr, (X[va] - mu) / sd)
                else:
                    pr = fit_predict(s, Ztr, ytr, Zva)
                d = preds[todo.index(s)].setdefault(sid, np.full(len(idx), -1))
                d[va] = pr
        E.log(f"  {name} {sid} done ({time.time() - t0:.0f}s)")
    for s in todo:
        res = {"kind": kind, "name": name, "recipe": rec, "spec": list(s), "copies": copies, "splits": {},
               "feat_dims": X.shape[1], "feat_seconds": t_feat}
        tot = out = 0
        for sid, pr in preds[todo.index(s)].items():
            m = pr >= 0
            yt = y[idx][m]
            wrong = pr[m] != yt
            pairswap = np.isin(yt, E.PAIR) & np.isin(pr[m], E.PAIR)
            res["splits"][sid] = {"errors": int(wrong.sum()), "outside_pair": int((wrong & ~pairswap).sum()),
                                  "wrong_idx": idx[m][wrong].tolist(), "wrong_pred": pr[m][wrong].tolist()}
            tot += int(wrong.sum()); out += int((wrong & ~pairswap).sum())
        res["errors_mean"] = tot / len(SPLITS)
        res["outside_mean"] = out / len(SPLITS)
        res["seconds"] = time.time() - t0
        (OUT / f"{tag(kind, rec, s, copies)}.json").write_text(json.dumps(res, default=str))
        E.log(f"{kind} {name} {s}: errors {res['errors_mean']:.1f}, outside pair {res['outside_mean']:.1f}")


def table(kind=None):
    rows = [json.loads(p.read_text()) for p in OUT.glob("*.json")]
    return [r for r in rows if kind is None or r["kind"] == kind]
