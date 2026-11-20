"""
pair_screen.py - cheap screen of Speed 20 vs 30 ideas on many splits (fold scores only).

    py -3.13 -m exploration.pair_screen --set P10 --opinions s1pair,digit,anchor      (from Abdallah/)
    py -3.13 -m exploration.pair_screen --set P10 --eval "s1pair+digit" "s1pair+digit+anchor"

Step 1 (--opinions): for every split of the set and every fold, fit the opinion on the fold's
training rows (20/30 originals + their copies, signs outside the fold and outside the test), and
score the fold's true Speed 20/30 photos. Saved per split in exploration/cache/pair/<opinion>/
(one float per photo, NaN where not scored; ~10 KB each).
Step 2 (--eval): combine any opinions with a logistic combiner, CROSS-FITTED over the folds:
fold f's photos are decided by a combiner fitted on the other 4 folds' scores (none of fold f's
labels is used). Counts 20->30 and 30->20 mistakes per split.

What it ignores: stage 1's routing (true 20/30 photos are assumed to reach the referee, non-20/30
photos are not scored). Stage 1's own score is approximated by a binary SVM on stage-1 features of
the 20/30 rows ('s1pair'). The full pipeline check is confirm.py.
"""
import argparse
import json
import time

import numpy as np
from joblib import Parallel, delayed
from sklearn.linear_model import LogisticRegression

from exploration import common as C

PAIR_CACHE = C.CACHE / "pair"
FULL_CACHE = C.CACHE / "opin"       # full mode: every fold photo of every class is scored


def registry():
    from exploration import opinions as O
    reg = dict(O.OPINIONS)
    try:
        from exploration import codex_opinions as CO           # Codex's additions, if present
        reg.update(CO.OPINIONS)
    except ImportError:
        pass
    return reg


def compute(op_name, split_ids, n_jobs=3, overwrite=False, full=False):
    reg = registry()
    op = reg[op_name]
    images, y, groups, _ = C.photos()
    out_dir = (FULL_CACHE if full else PAIR_CACHE) / op_name
    out_dir.mkdir(parents=True, exist_ok=True)
    todo = [s for s in split_ids if overwrite or not (out_dir / f"{s}.npy").exists()]
    if not todo:
        return
    if op.get("meta"):
        v = np.array([op["meta"](im) for im in images], np.float32)
        for s in todo:
            np.save(out_dir / f"{s}.npy", v)
        return
    X, T = C.rows(op_name, op["feature"], labels=op["labels"], all_originals=full)
    ctx = {"src": T["src"], "kind": T["kind"], "group": groups[T["src"]], "y": y[T["src"]]}
    splits = C.split_by_id(todo)
    for sid in todo:
        t = time.time()
        fop = C.fold_of_photo(splits[sid], groups)
        frow = fop[T["src"]]
        is_orig = T["kind"] == "orig"

        def one(f):
            C.wait_for_memory(0.8)
            tr = np.flatnonzero((frow != 0) & (frow != f) & np.isin(ctx["y"], op["labels"]))
            va = np.flatnonzero(is_orig & (frow == f))
            m = op["fit"](X, tr, ctx["y"][tr], ctx)
            return va, np.asarray(op["score"](m, X, va), np.float32)

        res = Parallel(n_jobs=n_jobs, backend="threading")(delayed(one)(f) for f in range(1, 6))
        sc = np.full(len(y), np.nan, np.float32)
        for va, s_ in res:
            sc[T["src"][va]] = s_
        np.save(out_dir / f"{sid}.npy", sc)
        C.log(f"{op_name} {sid}: done ({time.time() - t:.0f}s)")


def load(op_name, sid):
    return np.load(PAIR_CACHE / op_name / f"{sid}.npy")


def evaluate(combo, split_ids, C_comb=1.0, interact=False):
    """combo: list of opinion names. interact: also feed each score x (logsize - mean).
    Returns per split: dict(err, e20, e30, n)."""
    _, y, groups, _ = C.photos()
    splits = C.split_by_id(split_ids)
    out = {}
    for sid in split_ids:
        fop = C.fold_of_photo(splits[sid], groups)
        m = (fop > 0) & np.isin(y, C.PAIR)
        S = np.column_stack([load(o, sid)[m] for o in combo if o != "logsize"])
        assert not np.isnan(S).any(), (sid, combo)
        if "logsize" in combo or interact:
            compute("logsize", [sid])
            ls = load("logsize", sid)[m] - 3.7
            S = np.column_stack([S, ls] + ([S * ls[:, None]] if interact else []))
        yy, ff = (y[m] == 1).astype(int), fop[m]
        pred = np.empty(len(yy), int)
        for f in range(1, 6):
            tr, te = ff != f, ff == f
            lr = LogisticRegression(C=C_comb, max_iter=1000).fit(S[tr], yy[tr])
            pred[te] = lr.predict(S[te])
        e20 = int(np.sum((yy == 0) & (pred == 1)))
        e30 = int(np.sum((yy == 1) & (pred == 0)))
        out[sid] = dict(err=e20 + e30, e20=e20, e30=e30, n=int(m.sum()))
    return out


def table(combos, split_ids, base=None, interact_flags=None):
    base = base or combos[0]
    rb = evaluate(base.split("+"), split_ids)
    lines = ["| Opinions | Mistakes per split | Total | 20->30 | 30->20 | vs base: better / worse splits |",
             "|---|---|---:|---:|---:|---|"]
    res = {}
    for c in combos:
        inter = c.endswith("*")
        r = evaluate(c.rstrip("*").split("+"), split_ids, interact=inter)
        res[c] = r
        d = [r[s]["err"] - rb[s]["err"] for s in split_ids]
        lines.append(f"| {c} | " + " ".join(str(r[s]["err"]) for s in split_ids)
                     + f" | {sum(r[s]['err'] for s in split_ids)} | {sum(r[s]['e20'] for s in split_ids)}"
                     f" | {sum(r[s]['e30'] for s in split_ids)} | {sum(x < 0 for x in d)} / {sum(x > 0 for x in d)} |")
    return "\n".join(lines), res


# ----------------------------------------------------------------------------- nested check (Codex review)
NEST_CACHE = C.CACHE / "pairnest"


def compute_nested(op_name, split_ids, n_jobs=2):
    """Inner out-of-fold scores: for outer fold f and every other fold g, fit on the pool minus
    f and g, score fold g's true 20/30 photos. nest[f-1] then holds, for every photo outside fold f,
    a score from a model that saw neither fold f nor that photo's sign. A referee fitted on nest[f-1]
    is properly nested (fold f's signs never touch it), like train.py's inner fit."""
    reg = registry()
    op = reg[op_name]
    _, y, groups, _ = C.photos()
    out_dir = NEST_CACHE / op_name
    out_dir.mkdir(parents=True, exist_ok=True)
    todo = [s for s in split_ids if not (out_dir / f"{s}.npy").exists()]
    if not todo:
        return
    X, T = C.rows(op_name, op["feature"], labels=op["labels"], all_originals=False)
    ctx = {"src": T["src"], "kind": T["kind"], "group": groups[T["src"]], "y": y[T["src"]]}
    splits = C.split_by_id(todo)
    for sid in todo:
        t = time.time()
        frow = C.fold_of_photo(splits[sid], groups)[T["src"]]
        is_orig = T["kind"] == "orig"

        def one(fg):
            f, g = fg
            C.wait_for_memory(0.8)
            tr = np.flatnonzero((frow != 0) & (frow != f) & (frow != g))
            va = np.flatnonzero(is_orig & (frow == g))
            m = op["fit"](X, tr, ctx["y"][tr], ctx)
            return f, va, np.asarray(op["score"](m, X, va), np.float32)

        jobs = [(f, g) for f in range(1, 6) for g in range(1, 6) if g != f]
        res = Parallel(n_jobs=n_jobs, backend="threading")(delayed(one)(fg) for fg in jobs)
        nest = np.full((5, len(y)), np.nan, np.float32)
        for f, va, sc in res:
            nest[f - 1, T["src"][va]] = sc
        np.save(out_dir / f"{sid}.npy", nest)
        C.log(f"nested {op_name} {sid}: done ({time.time() - t:.0f}s)")


def evaluate_nested(combo, split_ids, C_comb=1.0):
    """Same as evaluate(), but fold f's referee is fitted on nest[f-1] (properly nested)."""
    _, y, groups, _ = C.photos()
    splits = C.split_by_id(split_ids)
    out = {}
    for sid in split_ids:
        fop = C.fold_of_photo(splits[sid], groups)
        m = (fop > 0) & np.isin(y, C.PAIR)
        S = np.column_stack([load(o, sid)[m] for o in combo])
        N = np.stack([np.load(NEST_CACHE / o / f"{sid}.npy")[:, m] for o in combo], axis=2)   # 5 x n x k
        yy, ff = (y[m] == 1).astype(int), fop[m]
        pred = np.empty(len(yy), int)
        for f in range(1, 6):
            tr, te = ff != f, ff == f
            assert not np.isnan(N[f - 1][tr]).any()
            lr = LogisticRegression(C=C_comb, max_iter=1000).fit(N[f - 1][tr], yy[tr])
            pred[te] = lr.predict(S[te])
        e20 = int(np.sum((yy == 0) & (pred == 1)))
        e30 = int(np.sum((yy == 1) & (pred == 0)))
        out[sid] = dict(err=e20 + e30, e20=e20, e30=e30, n=int(m.sum()))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--set", default="P10")
    ap.add_argument("--splits", help="comma list of split ids (overrides --set)")
    ap.add_argument("--opinions", default="")
    ap.add_argument("--eval", nargs="*", default=[])
    ap.add_argument("--jobs", type=int, default=3)
    ap.add_argument("--full", action="store_true", help="score every fold photo (for full_eval.py)")
    ap.add_argument("--out", help="write the eval table (markdown) here")
    ap.add_argument("--nested", default="", help="opinions to compute nested inner scores for")
    a = ap.parse_args()
    ids = a.splits.split(",") if a.splits else ([d["id"] for d in C.all_splits()] if a.set == "ALL" else C.SCREEN_SETS[a.set])
    for o in [x for x in a.opinions.split(",") if x]:
        compute(o, ids, n_jobs=a.jobs, full=a.full)
        C.drop_rows()
    for o in [x for x in a.nested.split(",") if x]:
        compute_nested(o, ids, n_jobs=a.jobs)
        C.drop_rows()
    if a.eval:
        md, res = table(a.eval, ids)
        print(md)
        if a.out:
            C.RESULTS.mkdir(exist_ok=True)
            p = C.RESULTS / a.out
            p.write_text(f"# Pair screen on {a.set if not a.splits else a.splits}\n\nSplits: {', '.join(ids)}\n\n"
                         + md + "\n", encoding="utf-8")
            p.with_suffix(".json").write_text(json.dumps(res, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
