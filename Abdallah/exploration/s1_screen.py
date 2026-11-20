"""
s1_screen.py - cheap screen of 5-class (stage-1 / whole-pipeline) ideas on a few splits (folds only).

    py -3.13 -m exploration.s1_screen --set S4 --variants base,mine          (from Abdallah/)
    py -3.13 -m exploration.s1_screen --set S4 --report base,mine

For every split of the set and every fold: fit the variant on the fold's training rows
(originals + train.py's copies whose sign is outside the fold and outside the test), predict the
fold's photos. Saved per split in exploration/cache/s1/<variant>/<split>.npz:
    pred  (label per photo, -1 = not scored)     pair (score, positive = Speed 30; NaN if none)
    dec   (optional: per-photo class scores; for SVM variants the 10 one-vs-one scores)
What is counted per split:
    errors            all 5-class mistakes of the variant alone
    outside the pair  mistakes stage 2 cannot repair (true class or answer is not 20/30)
    approx. full      outside the pair + the 20/30 mistakes after the referee, i.e. the variant's
                      pair score combined with today's digit specialist (cached by pair_screen.py)
                      by a cross-fitted logistic combiner. A guide only; confirm.py is the real check.

Light recipe (to fit in memory while other jobs run): no 12%/18% crop copies by default
(--crops 0.12,0.18 adds them), features kept as float16, scaler + PCA done in chunks.

A variant (dict in S1VARIANTS here, or in exploration/codex_s1.py) has:
    feature(img, crop=0.15) -> 1-D vector
    fit(X, rows, labels, ctx) -> model         ctx: per-row 'src', 'kind', 'group', 'y'
    predict(model, X, rows) -> (labels, pair score positive = Speed 30 or None[, class scores n x 5])
"""
import argparse
import json
import time

import numpy as np
from joblib import Parallel, delayed
from sklearn.linear_model import LogisticRegression

from exploration import common as C
from pipeline import features as F

S1_CACHE = C.CACHE / "s1"
S1VARIANTS = {}


def svm5_fit(k=192, C_=10.0):
    def fit(X, rows, labels, ctx):
        return C.LeanSVM(k=k, C=C_).fit(X, rows, labels)
    return fit


def svm5_predict(m, X, rows):
    """labels, 20-vs-30 score (positive = 30), and all 10 one-vs-one scores (column order of
    sklearn: (0,1) (0,2) (0,3) (0,4) (1,2) (1,3) (1,4) (2,3) (2,4) (3,4); positive = first class)."""
    Z = m.pca.transform(X, rows)
    svc = m.svc
    old = svc.decision_function_shape
    svc.decision_function_shape = "ovo"
    try:
        ovo = svc.decision_function(Z)
    finally:
        svc.decision_function_shape = old
    return svc.predict(Z), -ovo[:, 0], ovo


def variant(name, feature, fit=None, predict=None, about=""):
    S1VARIANTS[name] = dict(name=name, feature=feature, fit=fit or svm5_fit(), predict=predict or svm5_predict,
                            about=about)


variant("base", lambda img, crop=0.15: F.stage1_features(img, crop), about="today's stage-1 features + SVM")


def registry():
    reg = dict(S1VARIANTS)
    for mod in ("exploration.s1_variants", "exploration.codex_s1"):
        try:
            reg.update(__import__(mod, fromlist=["S1VARIANTS"]).S1VARIANTS)
        except ImportError:
            pass
    return reg


def cache_dir(name, crops):
    return S1_CACHE / (name + ("" if not crops else "_mc"))


def compute(name, split_ids, crops=(), n_jobs=2, overwrite=False):
    v = registry()[name]
    _, y, groups, _ = C.photos()
    out = cache_dir(name, crops)
    out.mkdir(parents=True, exist_ok=True)
    todo = [s for s in split_ids if overwrite or not (out / f"{s}.npz").exists()]
    if not todo:
        return
    X, T = C.rows("s1_" + name, v["feature"], labels=None, crops=crops)
    ctx = {"src": T["src"], "kind": T["kind"], "group": groups[T["src"]], "y": y[T["src"]]}
    splits = C.split_by_id(todo)
    for sid in todo:
        t = time.time()
        frow = C.fold_of_photo(splits[sid], groups)[T["src"]]
        is_orig = T["kind"] == "orig"

        def one(f):
            C.wait_for_memory(0.8)
            tr = np.flatnonzero((frow != 0) & (frow != f))
            va = np.flatnonzero(is_orig & (frow == f))
            m = v["fit"](X, tr, ctx["y"][tr], ctx)
            out_ = v["predict"](m, X, va)
            p, s = out_[0], out_[1]
            dec = np.asarray(out_[2], np.float32) if len(out_) > 2 and out_[2] is not None else None
            return va, np.asarray(p), (None if s is None else np.asarray(s, np.float32)), dec

        res = Parallel(n_jobs=n_jobs, backend="threading")(delayed(one)(f) for f in range(1, 6))
        pred = np.full(len(y), -1, np.int8)
        pair = np.full(len(y), np.nan, np.float32)
        dec = None
        for va, p, s, d_ in res:
            pred[T["src"][va]] = p
            if s is not None:
                pair[T["src"][va]] = s
            if d_ is not None:
                if dec is None:
                    dec = np.full((len(y), d_.shape[1]), np.nan, np.float32)
                dec[T["src"][va]] = d_
        np.savez(out / f"{sid}.npz", pred=pred, pair=pair, **({} if dec is None else {"dec": dec}))
        e = int(np.sum((pred >= 0) & (pred != y)))
        C.log(f"{name} {sid}: {e} errors ({time.time() - t:.0f}s)")


def summary(name, sid, crops=(), digit_opinion="digit"):
    _, y, groups, _ = C.photos()
    d = np.load(cache_dir(name, crops) / f"{sid}.npz")
    pred, pair = d["pred"], d["pair"]
    m = pred >= 0
    err = m & (pred != y)
    inpair = np.isin(y, C.PAIR) & np.isin(pred, C.PAIR)
    r = dict(errors=int(err.sum()), outside=int((err & ~inpair).sum()), swaps=int((err & inpair).sum()))
    # approximate full pipeline: referee = logistic(pair score, digit specialist), cross-fitted by fold
    from exploration.pair_screen import PAIR_CACHE
    dp = PAIR_CACHE / digit_opinion / f"{sid}.npy"
    if dp.exists() and not np.isnan(pair[m]).all():
        dig = np.load(dp)
        fop = C.fold_of_photo(C.split_by_id([sid])[sid], groups)
        tp = m & np.isin(y, C.PAIR)                      # true 20/30 photos (what the combiner learns from)
        routed = m & np.isin(pred, C.PAIR)               # what the referee decides
        need = routed & ~np.isnan(dig)
        final = pred.astype(int).copy()
        for f in range(1, 6):
            tr = tp & (fop != f)
            lr = LogisticRegression(C=1.0).fit(np.c_[pair[tr], dig[tr]], (y[tr] == 1).astype(int))
            te = need & (fop == f)
            if te.any():
                final[te] = lr.predict(np.c_[pair[te], dig[te]])
        r["approx_full"] = int(np.sum(m & (final != y)))
        r["routed_without_digit_score"] = int((routed & np.isnan(dig)).sum())
    return r


def report(names, split_ids, crops=()):
    lines = ["| Variant | Errors per split | Total | Outside the pair | Approx. full pipeline |", "|---|---|---:|---:|---:|"]
    res = {}
    for n in names:
        rs = {s: summary(n, s, crops) for s in split_ids}
        res[n] = rs
        lines.append(f"| {n} | " + " ".join(str(rs[s]["errors"]) for s in split_ids)
                     + f" | {sum(r['errors'] for r in rs.values())} | {sum(r['outside'] for r in rs.values())}"
                     f" | {sum(r.get('approx_full', -1) for r in rs.values())} |")
    return "\n".join(lines), res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--set", default="S4")
    ap.add_argument("--splits")
    ap.add_argument("--variants", default="")
    ap.add_argument("--report", default="")
    ap.add_argument("--crops", default="", help="e.g. 0.12,0.18 to add train.py's crop copies")
    ap.add_argument("--jobs", type=int, default=2)
    ap.add_argument("--out")
    a = ap.parse_args()
    ids = a.splits.split(",") if a.splits else ([d["id"] for d in C.all_splits()] if a.set == "ALL" else C.SCREEN_SETS[a.set])
    crops = tuple(float(c) for c in a.crops.split(",") if c)
    for n in [x for x in a.variants.split(",") if x]:
        compute(n, ids, crops, n_jobs=a.jobs)
        C.drop_rows()
    if a.report:
        md, res = report(a.report.split(","), ids, crops)
        print(md)
        if a.out:
            p = C.RESULTS / a.out
            p.write_text(f"# Stage-1 screen\n\nSplits: {', '.join(ids)}; crop copies: {crops or 'none'}\n\n{md}\n",
                         encoding="utf-8")
            p.with_suffix(".json").write_text(json.dumps(res, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
