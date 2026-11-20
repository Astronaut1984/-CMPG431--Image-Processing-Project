"""
final_scores.py - score the CHOSEN finalists and the baseline on the 21 tests and the outside test, once.

    py -3.13 -m exploration.final_scores --pipelines "base_mc:digit" "base_mc:digit+anchor|digit12" ...

Run only after exploration/CHOICE.md is written (it refuses otherwise).
A pipeline is "<stage-1 cache>:<20/30 referee opinions>[|<30-vs-trucks referee opinions>]".
For every test id (21): one model per pipeline trained on ALL of that test's non-test signs
(originals + train.py's copies), then it answers
    - the test's photos (signs it never saw),
    - the 2,250 outside clean photos and the 2,250 outside damaged photos.
Each referee is the logistic combiner fitted on the out-of-fold scores of that test's shuffle-0
split (its 5 fold models, cached by s1_screen.py / pair_screen.py --full): the same "inner folds"
idea as train.py, with the split's own folds.
The grouping add-on (grouping.local_vote, settings frozen before any test score) is applied to the
same answers within each test set and within each outside set, and stored alongside.
Writes exploration/results/final_<tag>.json (per-photo answers).
"""
import argparse
import json
import time

import numpy as np
from sklearn.linear_model import LogisticRegression

from exploration import common as C
from exploration import full_eval as FE
from exploration import grouping as GR
from pipeline.images import decode_image

OUTSIDE = C.ABD / "images" / "outside_tests"
KINDS = ("test", "clean", "damaged")


def outside(kind):
    files = sorted((OUTSIDE / kind).rglob("*.png"))
    return [decode_image(p.read_bytes()) for p in files], np.array([int(p.parent.name) for p in files]), \
        [f"{p.parent.name}/{p.name}" for p in files]


def test_ids():
    seen = []
    for s in C.all_splits():
        if s["test_id"] not in seen:
            seen.append(s["test_id"])
    return seen


def first_split(tid):
    return next(s for s in C.all_splits() if s["test_id"] == tid and s["shuffle"] == 0)


def extract(fn, ims, n_jobs=8):
    from joblib import Parallel, delayed
    return np.stack(Parallel(n_jobs=n_jobs, backend="threading")(delayed(fn)(im) for im in ims)).astype(np.float16)


def parse(p):
    s1, _, rest = p.partition(":")
    main_, _, truck = rest.partition("|")
    return s1, [o for o in main_.split("+") if o], [o for o in truck.split("+") if o]


def opinion_scores(names, groups, y, out_sets, tids):
    """{tid: {op: {"test": (photo idx, scores), "clean": scores, "damaged": scores}}}"""
    from exploration import pair_screen as PS
    reg = PS.registry()
    res = {tid: {} for tid in tids}
    for o in names:
        op = reg[o]
        X, T = C.rows(o, op["feature"], labels=op["labels"], all_originals=True)
        g, yy = groups[T["src"]], y[T["src"]]
        ctx = {"src": T["src"], "kind": T["kind"], "group": g, "y": yy}
        Oo = {k: extract(lambda im: op["feature"](im, crop=0.15), ims) for k, (ims, _, _) in out_sets.items()}
        for tid in tids:
            test = list(first_split(tid)["test_tracks"])
            tr = np.flatnonzero(~np.isin(g, test) & np.isin(yy, op["labels"]))
            te = np.flatnonzero((T["kind"] == "orig") & np.isin(g, test))
            C.wait_for_memory(0.8)
            mo = op["fit"](X, tr, yy[tr], ctx)
            res[tid][o] = {"test": (T["src"][te], np.asarray(op["score"](mo, X, te)))}
            for k in Oo:
                res[tid][o][k] = np.asarray(op["score"](mo, Oo[k], np.arange(len(Oo[k]))))
        C.log(f"opinion {o} done for {len(tids)} tests")
        C.drop_rows()
        del X
    return res


def stage1_answers(s1_name, groups, y, out_sets, tids):
    """{tid: {"test": (photo idx, pred, pair, ovo), "clean": (pred, pair, ovo), ...}}"""
    from exploration import s1_screen as SS
    key = s1_name[:-3] if s1_name.endswith("_mc") else s1_name
    crops = (0.12, 0.18) if s1_name.endswith("_mc") else ()
    v = SS.registry()[key]
    X1, T1 = C.rows("s1_" + key, v["feature"], labels=None, crops=crops)
    g = groups[T1["src"]]
    ctx = {"src": T1["src"], "kind": T1["kind"], "group": g, "y": y[T1["src"]]}
    O1 = {k: extract(lambda im: v["feature"](im, crop=0.15), ims) for k, (ims, _, _) in out_sets.items()}
    res = {}
    for tid in tids:
        t = time.time()
        test = list(first_split(tid)["test_tracks"])
        tr = np.flatnonzero(~np.isin(g, test))
        te = np.flatnonzero((T1["kind"] == "orig") & np.isin(g, test))
        C.wait_for_memory(1.0)
        m = v["fit"](X1, tr, ctx["y"][tr], ctx)
        r = {"test": (T1["src"][te], *v["predict"](m, X1, te))}
        for k in O1:
            r[k] = v["predict"](m, O1[k], np.arange(len(O1[k])))
        res[tid] = r
        C.log(f"stage 1 {s1_name} {tid} ({time.time() - t:.0f}s)")
        del m
    C.drop_rows()
    return res


def decide(pred, pair, ovo, opin_cols, truck_cols, ref, ref2):
    final = np.asarray(pred).astype(int).copy()
    if ref2 is not None:
        r2 = np.isin(final, (1, 2))
        if r2.any():
            S2 = np.column_stack([ovo[:, 4]] + truck_cols)
            final[r2] = np.where(ref2.predict(S2[r2]) == 1, 2, 1)
    prob30 = np.full(len(final), np.nan)
    routed = np.isin(final, C.PAIR)
    if routed.any():
        S = np.column_stack([pair] + opin_cols)
        prob30[routed] = ref.predict_proba(S[routed])[:, 1]
        final[routed] = np.where(prob30[routed] > 0.5, 1, 0)
    return final, prob30


def referees(s1_name, ops, tops, sid, y, groups):
    fop = C.fold_of_photo(C.split_by_id([sid])[sid], groups)
    _, S = FE.referee_inputs(s1_name, ops, sid)
    tp = (fop > 0) & np.isin(y, C.PAIR)
    ref = LogisticRegression(C=1.0, max_iter=1000).fit(S[tp], (y[tp] == 1).astype(int))
    ref2 = None
    if tops:
        _, _, ovo = FE.load_s1(s1_name, sid)
        S2 = np.column_stack([ovo[:, 4]] + [np.load(FE.FULL_CACHE / o / f"{sid}.npy") for o in tops])
        tp2 = (fop > 0) & np.isin(y, (1, 2))
        ref2 = LogisticRegression(C=1.0, max_iter=1000).fit(S2[tp2], (y[tp2] == 2).astype(int))
    return ref, ref2


def grouped(images, final, prob30, pred1):
    conf = np.where(np.isnan(prob30), 1.0, np.abs(prob30 - 0.5) * 2)
    idx = np.arange(len(images))
    Z = GR.s1_space(images, idx)
    ls = np.log([min(im.shape[:2]) for im in images])
    return GR.local_vote(final, conf, Z, ls, GR.FAMILY[np.asarray(pred1).astype(int)])


def run(pipelines):
    assert (C.HERE / "CHOICE.md").exists(), "write CHOICE.md first"
    images, y, groups, names = C.photos()
    out_sets = {k: outside(k) for k in ("clean", "damaged")}
    tids = test_ids()
    parsed = [parse(p) for p in pipelines]
    s1s = sorted({p[0] for p in parsed})
    ops_all = sorted({o for p in parsed for o in p[1] + p[2]})
    S1 = {s: stage1_answers(s, groups, y, out_sets, tids) for s in s1s}
    OP = opinion_scores(ops_all, groups, y, out_sets, tids)
    for p, (s1, ops, tops) in zip(pipelines, parsed):
        tag = p.replace(":", "__").replace("+", "-").replace("|", "__trucks_")
        rep = {"pipeline": p, "tests": {}}
        for tid in tids:
            sid = first_split(tid)["id"]
            ref, ref2 = referees(s1, ops, tops, sid, y, groups)
            r = {}
            for k in KINDS:
                if k == "test":
                    src, pred, pair, ovo = S1[s1][tid]["test"]
                    cols = []
                    for o in ops + tops:
                        so, sc = OP[tid][o]["test"]
                        assert (so == src).all()
                        cols.append(sc)
                    ims = [images[i] for i in src]
                else:
                    pred, pair, ovo = S1[s1][tid][k]
                    cols = [OP[tid][o][k] for o in ops + tops]
                    ims = out_sets[k][0]
                final, prob30 = decide(pred, pair, ovo, cols[:len(ops)], cols[len(ops):], ref, ref2)
                g = grouped(ims, final, prob30, pred)
                if k == "test":
                    full, fullg = np.full(len(y), -1), np.full(len(y), -1)
                    full[src], fullg[src] = final, g
                    r["test_pred"], r["test_pred_grouped"] = full.tolist(), fullg.tolist()
                else:
                    r[f"outside_{k}"], r[f"outside_{k}_grouped"] = final.tolist(), g.tolist()
            rep["tests"][tid] = r
        path = C.RESULTS / f"final_{tag}.json"
        path.write_text(json.dumps(rep, separators=(",", ":")), encoding="utf-8")
        summarise(rep, out_sets, y, p)


def summarise(rep, out_sets, y, name):
    for suffix in ("", "_grouped"):
        acc = {k: [] for k in KINDS}
        for tid, r in rep["tests"].items():
            tp = np.array(r["test_pred" + suffix])
            m = tp >= 0
            acc["test"].append((int(np.sum(tp[m] != y[m])), C.weighted_f1(y[m], tp[m])))
            for k in ("clean", "damaged"):
                pp = np.array(r[f"outside_{k}{suffix}"])
                acc[k].append((int(np.sum(pp != out_sets[k][1])), C.weighted_f1(out_sets[k][1], pp)))
        print(name + (" + grouping" if suffix else ""), " | ".join(
            f"{k}: mean mistakes {np.mean([a[0] for a in v]):.2f}, wF1 {np.mean([a[1] for a in v]):.5f}" for k, v in acc.items()))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pipelines", nargs="+", required=True)
    run(ap.parse_args().pipelines)


if __name__ == "__main__":
    main()
