"""
evaluate.py — honest validation of the design choices.

    python evaluate.py --data "<Training Set.zip or folder>"

* Cross-validation is GROUPED BY TRACK (StratifiedGroupKFold): all 30 frames of
  one physical sign are either in train or in validation, never both.
* Repeated with several shuffles; we report the pooled out-of-fold weighted F1.
* Augmented copies are generated from TRAINING folds only.
* Stress test: every validation image is also scored after one random synthetic
  defect (glare, occlusion, blur, ...) to see how the model degrades.
Writes results/<out>.json and prints a table.
"""

import argparse
import functools
import json
import pathlib
import time

import numpy as np
from joblib import Parallel, delayed
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.model_selection import StratifiedGroupKFold

import augment as A
import features as F
from data import load_training_set
from model import TwoStageSignClassifier, make_svm

HERE = pathlib.Path(__file__).resolve().parent
N_JOBS = 10
MULTI_CROPS = (0.12, 0.18)


def feats(imgs, fn):
    return np.stack(Parallel(n_jobs=N_JOBS, backend="threading")(delayed(fn)(im) for im in imgs))


def build_augmented(images, y, k_rare, k_defect, seed=0):
    """Return index of source image + augmented images (made once, reused by all folds)."""
    rng = np.random.default_rng(seed)
    src, out, kind = [], [], []
    for i, (im, lab) in enumerate(zip(images, y)):
        for _ in range(k_rare if lab == 0 else 0):              # extra Speed 20 poses
            src.append(i); out.append(A.jitter(im, rng)); kind.append("rare")
        for _ in range(k_defect):                                # defect copies, every class
            src.append(i); out.append(A.corrupt(A.jitter(im, rng) if lab == 0 else im, rng)); kind.append("defect")
    return np.array(src), out, np.array(kind)


def build_transplants(images, y, k, seed=7):
    """k digit transplants per Speed 20 image in each direction (augment.transplant):
    its "2" into random Speed 30 signs (label 0), and random Speed 30 "3"s into it (label 1).
    Returns src (image giving the digit and label), src2 (host image), images, kind."""
    rng = np.random.default_rng(seed)
    i30 = np.flatnonzero(y == 1)
    src, src2, out, kind = [], [], [], []
    for i in np.flatnonzero(y == 0):
        for _ in range(k):
            h = int(rng.choice(i30))
            src.append(i); src2.append(h); out.append(A.transplant(images[h], images[i])); kind.append("tp20")
        for _ in range(k):
            d = int(rng.choice(i30))
            src.append(d); src2.append(i); out.append(A.transplant(images[i], images[d])); kind.append("tp30")
    return np.array(src, int), np.array(src2, int), out, np.array(kind)


def choose_threshold(scores, y01):
    """Stage-2 threshold that maximises pair accuracy; ties -> closest to 0."""
    grid = np.linspace(-1.0, 1.0, 41)
    acc = np.array([np.mean((scores >= t).astype(int) == y01) for t in grid])
    best = np.flatnonzero(acc >= acc.max() - 1e-9)
    return float(grid[best[np.argmin(np.abs(grid[best]))]])


# ----------------------------------------------------------------------------- data + features
def prepare(data, sets=("s1", "digit"), log=print, k_transplant=0):
    """Features for: originals, augmented pool, multi-crop copies, stress copies.
    k_transplant > 0 appends that many digit transplants per Speed 20 image and direction
    to the pool (kinds "tp20" / "tp30"); configs opt in through their aug_mask."""
    t0 = time.time()
    images, y, g, _ = load_training_set(data)
    src, aug_imgs, kind = build_augmented(images, y, k_rare=10, k_defect=1)
    src2 = np.full(len(src), -1)
    if k_transplant:
        ts, ts2, timgs, tkind = build_transplants(images, y, k_transplant)
        src, src2, kind = np.concatenate([src, ts]), np.concatenate([src2, ts2]), np.concatenate([kind, tkind])
        aug_imgs = aug_imgs + timgs
    rng = np.random.default_rng(123)
    names = list(A.DEFECTS)
    stress_kind = np.array([names[i % len(names)] for i in range(len(images))])
    rng.shuffle(stress_kind)                                      # one defect per image, balanced
    stress_imgs = [A.corrupt(im, rng, k) for im, k in zip(images, stress_kind)]

    base = sorted({p for s in sets for p in s.split("+")})        # "digit+symbol" -> both parts
    X, AUG, MC, ST = {}, {}, {}, {}
    for s in base:
        fn = F.FEATURE_SETS[s]
        X[s], AUG[s], ST[s] = feats(images, fn), feats(aug_imgs, fn), feats(stress_imgs, fn)
        MC[s] = np.vstack([feats(images, functools.partial(fn, crop=c)) for c in MULTI_CROPS])
        log(f"  features {s}: {X[s].shape[1]}  ({time.time()-t0:.0f}s)")
    for s in sets:                                                # combined sets = concatenation
        if "+" in s:
            parts = s.split("+")
            for D in (X, AUG, MC, ST):
                D[s] = np.hstack([D[p] for p in parts])
    mc_src = np.tile(np.arange(len(y)), len(MULTI_CROPS))
    return dict(y=y, g=g, X=X, AUG=AUG, MC=MC, ST=ST, src=src, src2=src2, kind=kind,
                mc_src=mc_src, stress_kind=stress_kind)


def in_fold(ctx, rows):
    """Pool entries whose source image(s) are all in `rows` (transplants have two sources)."""
    src2 = ctx["src2"]
    return np.isin(ctx["src"], rows) & ((src2 < 0) | np.isin(src2, rows))


# ----------------------------------------------------------------------------- one fold
def run_fold(ctx, cfg, tr, te):
    y, g, src = ctx["y"], ctx["g"], ctx["src"]
    s1, s2 = cfg.get("s1", "s1"), cfg.get("s2", "digit")
    spec = tuple(cfg.get("spec", (0, 1)))
    use2 = cfg.get("stage2", False)

    aug1 = cfg["aug_mask"]
    aug2 = cfg.get("aug_mask2", aug1)                 # stage 2 may use a different augmented pool

    def training_rows(fs, aug):
        """Training-fold originals + their augmented / multi-crop copies, for feature set fs."""
        sel = in_fold(ctx, tr) & aug
        rows, labs = [ctx["X"][fs][tr], ctx["AUG"][fs][sel]], [y[tr], y[src[sel]]]
        if cfg.get("multicrop"):
            m = np.isin(ctx["mc_src"], tr)
            rows.append(ctx["MC"][fs][m]); labs.append(y[ctx["mc_src"][m]])
        return np.vstack(rows), np.concatenate(labs)

    T1, Ty = training_rows(s1, aug1)
    clf = TwoStageSignClassifier(s1=s1, s2=s2, spec=spec, C1=cfg.get("C1", 10), C2=cfg.get("C2", 10),
                                 kind1=cfg.get("kind1", "rbf"), pca1=cfg.get("pca1"),
                                 pca2=cfg.get("pca2"), use_stage2=use2,
                                 g1=cfg.get("g1", "scale"), g2=cfg.get("g2", "scale"))
    if use2:
        T2, T2y = training_rows(s2, aug2)
        m = np.isin(T2y, spec)
        clf.fit(T1, Ty, T2[m], T2y[m])
        if cfg.get("tune_t") and len(spec) == 2:
            # inner grouped CV on the training fold (pair images only) to pick the threshold
            idx = tr[np.isin(y[tr], spec)]
            inner = StratifiedGroupKFold(3, shuffle=True, random_state=1)
            sc, yy = [], []
            for itr, ite in inner.split(idx, y[idx], g[idx]):
                a, b = idx[itr], idx[ite]
                s2m = in_fold(ctx, a) & aug2
                rows = [ctx["X"][s2][a], ctx["AUG"][s2][s2m]]; labs = [y[a], y[src[s2m]]]
                if cfg.get("multicrop"):                  # same training recipe as the outer fit
                    mm = np.isin(ctx["mc_src"], a)
                    rows.append(ctx["MC"][s2][mm]); labs.append(y[ctx["mc_src"][mm]])
                svm = make_svm(cfg.get("C2", 10), cfg.get("g2", "scale"), pca=cfg.get("pca2")).fit(
                    np.vstack(rows), np.concatenate(labs))
                sc.append(svm.decision_function(ctx["X"][s2][b])); yy.append(y[b] == spec[1])
            clf.threshold = choose_threshold(np.concatenate(sc), np.concatenate(yy).astype(int))
    else:
        clf.fit(T1, Ty)
    X2te = ctx["X"][s2][te] if use2 else None
    S2te = ctx["ST"][s2][te] if use2 else None
    return {"te": te, "pred": clf.predict_features(ctx["X"][s1][te], X2te),
            "stress": clf.predict_features(ctx["ST"][s1][te], S2te), "t": clf.threshold,
            "n_sv": int(sum(len(getattr(p[-1], "support_", [])) for p in
                            [clf.stage1] + ([clf.stage2] if use2 else [])))}


# ----------------------------------------------------------------------------- scoring
def score(ctx, cfg, seeds=3, first_seed=0):
    """Pooled out-of-fold weighted F1 (mean over shuffles) + stress-test F1."""
    y = ctx["y"]
    f1s, sf1, cms, ts, nsv, per_def = [], [], [], [], [], {k: [] for k in A.DEFECTS}
    preds = []
    for seed in range(first_seed, first_seed + seeds):
        cv = StratifiedGroupKFold(5, shuffle=True, random_state=seed)
        folds = Parallel(n_jobs=3, backend="threading")(
            delayed(run_fold)(ctx, cfg, tr, te) for tr, te in cv.split(y, y, ctx["g"]))
        pred, sp = np.empty_like(y), np.empty_like(y)
        for f in folds:
            pred[f["te"]], sp[f["te"]] = f["pred"], f["stress"]
            ts.append(f["t"]); nsv.append(f["n_sv"])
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
        "stress_weighted_f1": float(np.mean(sf1)),
        "stress_accuracy_per_defect": {k: float(np.mean(v)) for k, v in per_def.items()},
        "thresholds": ts, "support_vectors_mean": float(np.mean(nsv)),
        "pred_per_seed": preds,                     # out-of-fold label of every image, per shuffle
    }


def show(name, r):
    cm = np.array(r["confusion_summed_over_seeds"]); s = r["seeds"]
    print(f"{name:34s} wF1 {r['weighted_f1_mean']:.4f}  err {r['errors_per_seed']:5.1f}  "
          f"[20->30 {cm[0,1]/s:4.1f} 30->20 {cm[1,0]/s:4.1f} 30->2 {cm[1,2]/s:4.1f}]  "
          f"stress {r['stress_weighted_f1']:.4f}  SV {r['support_vectors_mean']:.0f}", flush=True)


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
