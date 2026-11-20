"""
full_eval.py - full two-stage pipeline fold predictions, assembled from cached pieces.

    py -3.13 -m exploration.full_eval --s1 base_mc --combos "digit" "digit+anchor" "digit+anchor|digit12" --set ALL
    ("|" adds a second referee, Speed 30 vs No trucks, with the opinions after it)

Pieces (all fold-only, each photo scored by a model that never saw its sign):
- stage 1 (exploration/cache/s1/<s1>/<split>.npz, from s1_screen.py): 5-class answer + its own
  20-vs-30 score for every pool photo;
- referee opinions (exploration/cache/opin/<opinion>/<split>.npy, from pair_screen.py --full):
  one score per pool photo.
Decision, as in today's pipeline: stage 1's answer; if it is Speed 20 or 30, a logistic referee
over [stage-1 pair score, opinions...] re-decides. The referee for fold f is fitted on the true
20/30 photos of the OTHER 4 folds of the same split ("cross-fitted"; no label of fold f is used).
train.py instead fits it on inner folds; the difference is measured against the official
baseline run (comparison/results/abdallah_runs.json) in the report.
"""
import argparse
import json

import numpy as np
from sklearn.linear_model import LogisticRegression

from exploration import common as C
from exploration.pair_screen import FULL_CACHE
from exploration.s1_screen import S1_CACHE

FAMILIES = ("ali", "locked", "new")


def load_s1(s1, sid):
    d = np.load(S1_CACHE / s1 / f"{sid}.npz")
    return d["pred"].astype(int), d["pair"], (d["dec"] if "dec" in d.files else None)


def referee_inputs(s1, opinions, sid, use_s1=True):
    pred, pair, _ = load_s1(s1, sid)
    cols = ([pair] if use_s1 else []) + [np.load(FULL_CACHE / o / f"{sid}.npy") for o in opinions]
    return pred, np.column_stack(cols)


def fit_referees(S, y, fop, C_comb=1.0):
    """One logistic referee per fold, fitted on the other folds' true 20/30 photos."""
    tp = (fop > 0) & np.isin(y, C.PAIR)
    out = {}
    for f in range(1, 6):
        tr = tp & (fop != f)
        out[f] = LogisticRegression(C=C_comb, max_iter=1000).fit(S[tr], (y[tr] == 1).astype(int))
    return out


def predict_split(s1, opinions, sid, use_s1=True, return_prob=False, truck_ops=None):
    """Full-pipeline fold answers of one split. truck_ops: opinions for an optional second
    referee (Speed 30 vs No trucks) that re-decides photos stage 1 calls 30 or trucks, BEFORE
    the 20/30 referee (so a photo it moves to Speed 30 is then checked for 20 vs 30)."""
    _, y, groups, _ = C.photos()
    split = C.split_by_id([sid])[sid]
    fop = C.fold_of_photo(split, groups)
    pred, S = referee_inputs(s1, opinions, sid, use_s1)
    final = pred.copy()
    final[fop == 0] = -1
    if truck_ops:
        _, _, ovo = load_s1(s1, sid)
        S2 = np.column_stack([ovo[:, 4]] + [np.load(FULL_CACHE / o / f"{sid}.npy") for o in truck_ops])
        tp2 = (fop > 0) & np.isin(y, (1, 2))
        routed2 = (fop > 0) & np.isin(final, (1, 2))
        for f in range(1, 6):
            tr = tp2 & (fop != f)
            lr = LogisticRegression(C=1.0, max_iter=1000).fit(S2[tr], (y[tr] == 2).astype(int))
            te = routed2 & (fop == f)
            if te.any():
                final[te] = np.where(lr.predict(S2[te]) == 1, 2, 1)
    prob30 = np.full(len(y), np.nan)
    if opinions or use_s1:
        refs = fit_referees(S, y, fop)
        routed = (fop > 0) & np.isin(final, C.PAIR)
        for f in range(1, 6):
            te = routed & (fop == f)
            if te.any():
                assert not np.isnan(S[te]).any(), (sid, f, opinions)
                prob30[te] = refs[f].predict_proba(S[te])[:, 1]
                final[te] = np.where(prob30[te] > 0.5, 1, 0)
    return (final, prob30) if return_prob else final


def split_ids(name):
    if name == "ALL":
        return [s["id"] for s in C.all_splits()]
    if name in C.SCREEN_SETS:
        return C.SCREEN_SETS[name]
    return name.split(",")


def score(final, y, fop):
    m = fop > 0
    e = int(np.sum(final[m] != y[m]))
    return dict(errors=e, photos=int(m.sum()), wf1=C.weighted_f1(y[m], final[m]),
                e20_30=int(np.sum(m & (y == 0) & (final == 1))), e30_20=int(np.sum(m & (y == 1) & (final == 0))))


def official_baseline(sid):
    """Per-photo fold answers of today's pipeline from the main session's run, if present."""
    p = C.ABD / "comparison" / "results" / "abdallah_runs.json"
    if not p.exists():
        return None
    rep = json.loads(p.read_text(encoding="utf-8"))
    r = rep["splits"].get(sid)
    return None if r is None else np.array(r["fold_pred"])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--s1", default="base_mc")
    ap.add_argument("--combos", nargs="+", default=["digit"])
    ap.add_argument("--set", default="ALL")
    ap.add_argument("--out")
    a = ap.parse_args()
    _, y, groups, _ = C.photos()
    ids = split_ids(a.set)
    splits = C.split_by_id(ids)
    res = {}
    for c in a.combos:
        main_, _, truck = c.partition("|")
        ops = [o for o in main_.split("+") if o and o != "none"]
        tops = [o for o in truck.split("+") if o]
        res[c] = {}
        for sid in ids:
            fop = C.fold_of_photo(splits[sid], groups)
            res[c][sid] = score(predict_split(a.s1, ops, sid, truck_ops=tops), y, fop)
    base = a.combos[0]
    lines = [f"Stage 1: {a.s1}. Base = {base}.", "",
             "| Referee opinions | Mean mistakes per split | ali | locked | new | Splits better / worse than base | Mean weighted F1 |",
             "|---|---:|---:|---:|---:|---|---:|"]
    for c in a.combos:
        e = [res[c][s]["errors"] for s in ids]
        fam = {f: [res[c][s]["errors"] for s in ids if splits[s]["family"] == f] for f in FAMILIES}
        d = [res[c][s]["errors"] - res[base][s]["errors"] for s in ids]
        lines.append(f"| {c} | {np.mean(e):.2f} | " + " | ".join(f"{np.mean(fam[f]):.2f}" if fam[f] else "-" for f in FAMILIES)
                     + f" | {sum(x < 0 for x in d)} / {sum(x > 0 for x in d)} | {np.mean([res[c][s]['wf1'] for s in ids]):.5f} |")
    md = "\n".join(lines)
    print(md)
    if a.out:
        (C.RESULTS / a.out).write_text(md + "\n", encoding="utf-8")
        (C.RESULTS / a.out).with_suffix(".json").write_text(json.dumps(res, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
