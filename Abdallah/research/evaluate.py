"""
evaluate.py — honest validation of the design choices (full two-stage pipeline).

    python -m research.evaluate --data "<Training Set folder or zip>"      (run from Abdallah/)

* Cross-validation is GROUPED BY TRACK (StratifiedGroupKFold): all 30 frames of
  one physical sign are either in train or in validation, never both.
* Repeated with several shuffles; we report the pooled out-of-fold weighted F1.
* Augmented copies are generated from TRAINING folds only.
* Stress test: every validation image is also scored after one random synthetic
  defect (glare, occlusion, blur, ...) to see how the model degrades.
Writes research/results/<out>.json and prints a table. experiments.py builds on this.
"""

import argparse
import functools
import json
import pathlib
import time

import numpy as np
from joblib import Parallel, delayed
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.model_selection import StratifiedGroupKFold

from pipeline import augment as A
from pipeline.config import MULTI_CROPS
from pipeline.data import load_training_set
from pipeline.training import build_augmented
from pipeline.training import extract as feats                    # feats(images, fn) -> matrix
from research.cascade import Cascade, make_svm, pair_margin
from research.challenge import TYPES as CHALLENGE_TYPES, build_challenge
from research.methods import realistic_defect, transplant
from research.variants import FEATURE_SETS

HERE = pathlib.Path(__file__).resolve().parent


def choose_threshold(scores, y01):
    """Stage-2 threshold (pre-round-4 pipeline) with the best Speed 20 / 30 accuracy; on a tie, the one closest to 0."""
    grid = np.linspace(-1.0, 1.0, 41)
    acc = np.array([np.mean((scores >= t).astype(int) == y01) for t in grid])
    best = np.flatnonzero(acc >= acc.max() - 1e-9)
    return float(grid[best[np.argmin(np.abs(grid[best]))]])


def build_transplants(images, y, k, seed=7):
    """k digit transplants per Speed 20 image in each direction (methods.transplant):
    its "2" into random Speed 30 signs (label 0), and random Speed 30 "3"s into it (label 1).
    Returns src (image giving the digit and label), src2 (host image), images, kind."""
    rng = np.random.default_rng(seed)
    i30 = np.flatnonzero(y == 1)
    src, src2, out, kind = [], [], [], []
    for i in np.flatnonzero(y == 0):
        for _ in range(k):
            h = int(rng.choice(i30))
            src.append(i); src2.append(h); out.append(transplant(images[h], images[i])); kind.append("tp20")
        for _ in range(k):
            d = int(rng.choice(i30))
            src.append(d); src2.append(i); out.append(transplant(images[i], images[d])); kind.append("tp30")
    return np.array(src, int), np.array(src2, int), out, np.array(kind)


# ----------------------------------------------------------------------------- data + features
def prepare(data, sets=("s1", "digit"), log=print, k_transplant=0, round4=False):
    """Features for: originals, augmented pool, multi-crop copies, stress copies.
    k_transplant > 0 appends that many digit transplants per Speed 20 image and direction
    to the pool (kinds "tp20" / "tp30"); configs opt in through their aug_mask.
    round4=True also adds: one realistic-defect copy per image to the pool (kind "defect2"),
    the fixed challenge set (challenge.py), and digit features of the stress and challenge
    copies at the other crops (for crop-averaged scoring)."""
    t0 = time.time()
    images, y, g, _ = load_training_set(data)
    src, aug_imgs, kind = build_augmented(images, y, k_rare=10, k_defect=1, defect_fn=A.corrupt)   # pre-round-4 pool
    src2 = np.full(len(src), -1)
    if k_transplant:
        ts, ts2, timgs, tkind = build_transplants(images, y, k_transplant)
        src, src2, kind = np.concatenate([src, ts]), np.concatenate([src2, ts2]), np.concatenate([kind, tkind])
        aug_imgs = aug_imgs + timgs
    if round4:                                        # appended last: the pool above is unchanged
        rng4 = np.random.default_rng(11)
        d2 = [realistic_defect(A.jitter(im, rng4) if lab == 0 else im, rng4) for im, lab in zip(images, y)]
        src = np.concatenate([src, np.arange(len(images))]); src2 = np.concatenate([src2, np.full(len(images), -1)])
        kind = np.concatenate([kind, np.full(len(images), "defect2")]); aug_imgs = aug_imgs + d2
    rng = np.random.default_rng(123)
    names = list(A.DEFECTS)
    stress_kind = np.array([names[i % len(names)] for i in range(len(images))])
    rng.shuffle(stress_kind)                                      # one defect per image, balanced
    stress_imgs = [A.corrupt(im, rng, k) for im, k in zip(images, stress_kind)]

    base = sorted({p for s in sets for p in s.split("+")})        # "digit+symbol" -> both parts
    X, AUG, MC, ST = {}, {}, {}, {}
    for s in base:
        fn = FEATURE_SETS[s]
        X[s], AUG[s], ST[s] = feats(images, fn), feats(aug_imgs, fn), feats(stress_imgs, fn)
        MC[s] = np.vstack([feats(images, functools.partial(fn, crop=c)) for c in MULTI_CROPS])
        log(f"  features {s}: {X[s].shape[1]}  ({time.time()-t0:.0f}s)")
    for s in sets:                                                # combined sets = concatenation
        if "+" in s:
            parts = s.split("+")
            for D in (X, AUG, MC, ST):
                D[s] = np.hstack([D[p] for p in parts])
    CH, STMC, CHMC, challenge_kind = {}, {}, {}, None
    if round4:
        ch_imgs, challenge_kind = build_challenge(images)
        for s in base:
            fn = FEATURE_SETS[s]
            CH[s] = feats(ch_imgs, fn)
            if s.startswith("digit"):                             # extra crops, specialist only
                STMC[s] = np.vstack([feats(stress_imgs, functools.partial(fn, crop=c)) for c in MULTI_CROPS])
                CHMC[s] = np.vstack([feats(ch_imgs, functools.partial(fn, crop=c)) for c in MULTI_CROPS])
            log(f"  round-4 features {s} ({time.time()-t0:.0f}s)")
    mc_src = np.tile(np.arange(len(y)), len(MULTI_CROPS))
    return dict(y=y, g=g, X=X, AUG=AUG, MC=MC, ST=ST, src=src, src2=src2, kind=kind,
                mc_src=mc_src, stress_kind=stress_kind, CH=CH, STMC=STMC, CHMC=CHMC,
                challenge_kind=challenge_kind)


def in_fold(ctx, rows):
    """Pool entries whose source image(s) are all in `rows` (transplants have two sources)."""
    src2 = ctx["src2"]
    return np.isin(ctx["src"], rows) & ((src2 < 0) | np.isin(src2, rows))


# ----------------------------------------------------------------------------- one fold
def run_fold(ctx, cfg, tr, te):
    """Train on fold `tr`, predict fold `te` on clean, stress and (round 4) challenge copies.
    Round-4 options: tta = average the specialist's score over the 3 crops (idea 2);
    fusion = decide 20 vs 30 with a logistic model on stage-1 and stage-2 scores (idea 3)."""
    y, g, src = ctx["y"], ctx["g"], ctx["src"]
    s1, s2 = cfg.get("s1", "s1"), cfg.get("s2", "digit")
    spec = tuple(cfg.get("spec", (0, 1)))
    use2 = cfg.get("stage2", False)
    tta, fusion = cfg.get("tta", False), cfg.get("fusion", False)
    N = len(y)

    aug1 = cfg["aug_mask"]
    aug2 = cfg.get("aug_mask2", aug1)                 # stage 2 may use a different augmented pool

    def training_rows(fs, aug, rows):
        """Originals `rows` + their augmented / multi-crop copies, for feature set fs."""
        sel = in_fold(ctx, rows) & aug
        X, labs = [ctx["X"][fs][rows], ctx["AUG"][fs][sel]], [y[rows], y[src[sel]]]
        if cfg.get("multicrop"):
            m = np.isin(ctx["mc_src"], rows)
            X.append(ctx["MC"][fs][m]); labs.append(y[ctx["mc_src"][m]])
        return np.vstack(X), np.concatenate(labs)

    def digit_views(D, MCD, rows):
        """Specialist features of `rows` at the normal crop (+ the 12% and 18% crops when tta)."""
        more = [ctx[MCD][s2][rows], ctx[MCD][s2][N + rows]] if tta else []
        return ctx[D][s2][rows], more

    T1, Ty = training_rows(s1, aug1, tr)
    clf = Cascade(spec=spec, C1=cfg.get("C1", 10), C2=cfg.get("C2", 10),
                  kind1=cfg.get("kind1", "rbf"), pca1=cfg.get("pca1"),
                  pca2=cfg.get("pca2"), use_stage2=use2,
                  g1=cfg.get("g1", "scale"), g2=cfg.get("g2", "scale"))
    if use2:
        T2, T2y = training_rows(s2, aug2, tr)
        m = np.isin(T2y, spec)
        clf.fit(T1, Ty, T2[m], T2y[m])
        if (cfg.get("tune_t") or fusion) and len(spec) == 2:
            # inner grouped CV on the training fold (pair images): out-of-fold scores pick the
            # threshold, or (fusion) train the logistic model that combines both stages' scores
            idx = tr[np.isin(y[tr], spec)]
            inner = StratifiedGroupKFold(3, shuffle=True, random_state=1)
            sc, m1, yy = [], [], []
            for itr, ite in inner.split(idx, y[idx], g[idx]):
                a, b = idx[itr], idx[ite]
                svm = make_svm(cfg.get("C2", 10), cfg.get("g2", "scale"), pca=cfg.get("pca2")).fit(
                    *training_rows(s2, aug2, a))
                X2b, more = digit_views("X", "MC", b)
                sc.append(np.mean([svm.decision_function(X) for X in (X2b, *more)], axis=0))
                if fusion:                                # stage 1 refitted without b's signs
                    keep = tr[~np.isin(g[tr], g[b])]
                    st1 = make_svm(cfg.get("C1", 10), cfg.get("g1", "scale"), cfg.get("kind1", "rbf"),
                                   cfg.get("pca1")).fit(*training_rows(s1, aug1, keep))
                    m1.append(pair_margin(st1, ctx["X"][s1][b]))
                yy.append(y[b] == spec[1])
            y01 = np.concatenate(yy).astype(int)
            if fusion:
                clf.fusion = LogisticRegression(C=1.0).fit(np.c_[np.concatenate(m1), np.concatenate(sc)], y01)
            else:
                clf.threshold = choose_threshold(np.concatenate(sc), y01)
    else:
        clf.fit(T1, Ty)

    out = {"te": te, "t": clf.threshold,
           "n_sv": int(sum(len(getattr(p[-1], "support_", [])) for p in
                           [clf.stage1] + ([clf.stage2] if use2 else [])))}
    for name, D, MCD in (("pred", "X", "MC"), ("stress", "ST", "STMC"), ("challenge", "CH", "CHMC")):
        if not ctx[D]:                                    # no challenge set unless round4
            continue
        if use2:
            X2, more = digit_views(D, MCD, te)
            out[name] = clf.predict_features(ctx[D][s1][te], X2, more)
        else:
            out[name] = clf.predict_features(ctx[D][s1][te])
    return out


# ----------------------------------------------------------------------------- scoring
def score(ctx, cfg, seeds=3, first_seed=0):
    """Pooled out-of-fold weighted F1 (mean over shuffles) + stress-test F1 (+ challenge F1)."""
    y = ctx["y"]
    f1s, sf1, cms, ts, nsv, per_def = [], [], [], [], [], {k: [] for k in A.DEFECTS}
    preds, cf1, per_type = [], [], {k: [] for k in CHALLENGE_TYPES}
    has_ch = bool(ctx["CH"])
    for seed in range(first_seed, first_seed + seeds):
        cv = StratifiedGroupKFold(5, shuffle=True, random_state=seed)
        folds = Parallel(n_jobs=3, backend="threading")(
            delayed(run_fold)(ctx, cfg, tr, te) for tr, te in cv.split(y, y, ctx["g"]))
        pred, sp, cp = np.empty_like(y), np.empty_like(y), np.empty_like(y)
        for f in folds:
            pred[f["te"]], sp[f["te"]] = f["pred"], f["stress"]
            if has_ch:
                cp[f["te"]] = f["challenge"]
            ts.append(f["t"]); nsv.append(f["n_sv"])
        if has_ch:
            cf1.append(f1_score(y, cp, average="weighted"))
            for k in CHALLENGE_TYPES:
                m = ctx["challenge_kind"] == k
                per_type[k].append(float(np.mean(cp[m] == y[m])))
        f1s.append(f1_score(y, pred, average="weighted"))
        sf1.append(f1_score(y, sp, average="weighted"))
        for k in A.DEFECTS:
            m = ctx["stress_kind"] == k
            per_def[k].append(float(np.mean(sp[m] == y[m])))
        cms.append(confusion_matrix(y, pred))
        preds.append(pred.tolist())
    cm = np.sum(cms, axis=0)
    return {
        "weighted_f1_mean": float(np.mean(f1s)), "weighted_f1_per_seed": [float(v) for v in f1s],
        "errors_per_seed": float((cm.sum() - np.trace(cm)) / seeds),
        "confusion_summed_over_seeds": cm.tolist(), "seeds": seeds,
        "shuffle_seeds": list(range(first_seed, first_seed + seeds)),    # StratifiedGroupKFold random_state
        "stress_weighted_f1": float(np.mean(sf1)), "stress_f1_per_seed": [float(v) for v in sf1],
        "stress_accuracy_per_defect": {k: float(np.mean(v)) for k, v in per_def.items()},
        "thresholds": ts, "support_vectors_mean": float(np.mean(nsv)),
        "pred_per_seed": preds,                     # out-of-fold label of every image, per shuffle
        **({"challenge_weighted_f1": float(np.mean(cf1)), "challenge_f1_per_seed": [float(v) for v in cf1],
            "challenge_accuracy_per_type": {k: float(np.mean(v)) for k, v in per_type.items()}} if has_ch else {}),
    }


def show(name, r):
    cm = np.array(r["confusion_summed_over_seeds"]); s = r["seeds"]
    print(f"{name:34s} wF1 {r['weighted_f1_mean']:.4f}  err {r['errors_per_seed']:5.1f}  "
          f"[20->30 {cm[0,1]/s:4.1f} 30->20 {cm[1,0]/s:4.1f} 30->2 {cm[1,2]/s:4.1f}]  "
          f"stress {r['stress_weighted_f1']:.4f}  SV {r['support_vectors_mean']:.0f}"
          + (f"  challenge {r['challenge_weighted_f1']:.4f}" if "challenge_weighted_f1" in r else ""), flush=True)


def standard_configs(kind):
    none = np.zeros(len(kind), bool); rare = kind == "rare"; defect = kind == "defect"
    full = rare | defect
    return {
        "A_stage1":               dict(aug_mask=none),
        "B_stage1+rare_aug":      dict(aug_mask=rare),
        "C_stage1+rare+defects":  dict(aug_mask=full),
        "D_two_stage":            dict(aug_mask=full, stage2=True),
        "E_two_stage+tuned_t":    dict(aug_mask=full, stage2=True, tune_t=True),
        "F_E+multicrop":          dict(aug_mask=full, stage2=True, tune_t=True, multicrop=True),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--configs", default="all", help="e.g. A,C,E")
    ap.add_argument("--out", default="cv_results.json")
    args = ap.parse_args()

    ctx = prepare(args.data)
    configs = standard_configs(ctx["kind"])
    if args.configs != "all":
        configs = {k: v for k, v in configs.items() if k.split("_")[0] in args.configs.split(",")}
    results = {}
    for name, cfg in configs.items():
        results[name] = score(ctx, cfg, args.seeds)
        show(name, results[name])
    out = HERE / "results"; out.mkdir(exist_ok=True)
    (out / args.out).write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
