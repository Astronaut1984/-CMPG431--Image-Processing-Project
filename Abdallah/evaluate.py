"""
evaluate.py — honest validation of the design choices.

    python evaluate.py --data "<Training Set.zip or folder>"

* Cross-validation is GROUPED BY TRACK (StratifiedGroupKFold): all 30 frames of
  one physical sign are either in train or in validation, never both.
* Repeated with several shuffles; we report the pooled out-of-fold weighted F1.
* Augmented copies are generated from TRAINING folds only.
* Stress test: every validation image is also scored after each synthetic
  defect (glare, occlusion, blur, ...) to see how the model degrades.
Writes results/cv_results.json and prints a table.
"""

import argparse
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


def choose_threshold(scores, y01):
    """Stage-2 threshold that maximises pair accuracy; ties -> closest to 0."""
    grid = np.linspace(-1.0, 1.0, 41)
    acc = np.array([np.mean((scores >= t).astype(int) == y01) for t in grid])
    best = np.flatnonzero(acc >= acc.max() - 1e-9)
    return float(grid[best[np.argmin(np.abs(grid[best]))]])


def run_fold(cfg, tr, te, X1, X2, y, g, aug, X1s=None):
    src, A1, A2 = aug
    sel = np.isin(src, tr) & cfg["aug_mask"]          # only copies of TRAINING images
    T1 = np.vstack([X1[tr], A1[sel]]); Ty = np.concatenate([y[tr], y[src[sel]]])
    clf = TwoStageSignClassifier(C1=cfg.get("C1", 10), C2=cfg.get("C2", 10),
                                 g1=cfg.get("g1", "scale"), g2=cfg.get("g2", "scale"),
                                 use_stage2=cfg.get("stage2", False))
    if clf.use_stage2:
        m01 = np.isin(Ty, (0, 1))
        T2 = np.vstack([X2[tr], A2[sel]])[m01]
        clf.fit(T1, Ty, T2, Ty[m01])
        if cfg.get("tune_t"):
            # inner grouped CV on the training fold to pick the threshold
            idx01 = tr[np.isin(y[tr], (0, 1))]
            inner = StratifiedGroupKFold(3, shuffle=True, random_state=1)
            sc, yy = [], []
            for itr, ite in inner.split(idx01, y[idx01], g[idx01]):
                a, b = idx01[itr], idx01[ite]
                s2 = sel & np.isin(src, a)
                ytr = np.concatenate([y[a], y[src[s2]]])
                svm = make_svm(cfg.get("C2", 10), cfg.get("g2", "scale")).fit(np.vstack([X2[a], A2[s2]]), ytr)
                sc.append(svm.decision_function(X2[b])); yy.append(y[b])
            clf.threshold = choose_threshold(np.concatenate(sc), np.concatenate(yy))
    else:
        clf.fit(T1, Ty)
    out = {"te": te, "pred": clf.predict_features(X1[te], X2[te]), "t": clf.threshold}
    if X1s is not None:      # stress test on corrupted validation images
        out["stress"] = {k: clf.predict_features(v1[te], v2[te]) for k, (v1, v2) in X1s.items()}
    return out


def prepare(data, f1=F.stage1_features, f2=F.stage2_features, log=print):
    """Load images, compute features of originals, augmented pool and stress copies."""
    t0 = time.time()
    images, y, g, _ = load_training_set(data)
    X1, X2 = feats(images, f1), feats(images, f2)
    log(f"loaded {len(y)} images, features {X1.shape[1]} + {X2.shape[1]}  ({time.time()-t0:.0f}s)")
    # augmented pool: 10 extra Speed-20 poses + 1 defect copy per image
    src, aug_imgs, kind = build_augmented(images, y, k_rare=10, k_defect=1)
    A1, A2 = feats(aug_imgs, f1), feats(aug_imgs, f2)
    # stress-test copies of every original image, one per defect type
    rng = np.random.default_rng(123)
    Xs = {}
    for name in A.DEFECTS:
        cimgs = [A.corrupt(im, rng, name) for im in images]
        Xs[name] = (feats(cimgs, f1), feats(cimgs, f2))
    log(f"augmented pool {len(src)} + stress copies ready ({time.time()-t0:.0f}s)")
    return dict(y=y, g=g, X1=X1, X2=X2, aug=(src, A1, A2), kind=kind, Xs=Xs)


def standard_configs(kind):
    none = np.zeros(len(kind), bool); rare = kind == "rare"; defect = kind == "defect"
    return {
        "A_stage1":               dict(aug_mask=none),
        "B_stage1+rare_aug":      dict(aug_mask=rare),
        "C_stage1+rare+defects":  dict(aug_mask=rare | defect),
        "D_two_stage":            dict(aug_mask=rare | defect, stage2=True),
        "E_two_stage+tuned_t":    dict(aug_mask=rare | defect, stage2=True, tune_t=True),
    }


def score(ctx, cfg, seeds=3):
    """Pooled out-of-fold weighted F1 (mean over shuffles) + stress-test F1 per defect."""
    y, g, X1, X2, Xs = ctx["y"], ctx["g"], ctx["X1"], ctx["X2"], ctx["Xs"]
    f1s, stress, cms, ts = [], {k: [] for k in Xs}, [], []
    for seed in range(seeds):
        cv = StratifiedGroupKFold(5, shuffle=True, random_state=seed)
        folds = Parallel(n_jobs=5, backend="threading")(
            delayed(run_fold)(cfg, tr, te, X1, X2, y, g, ctx["aug"], Xs)
            for tr, te in cv.split(X1, y, g))
        pred = np.empty_like(y); sp = {k: np.empty_like(y) for k in Xs}
        for f in folds:
            pred[f["te"]] = f["pred"]; ts.append(f["t"])
            for k in Xs: sp[k][f["te"]] = f["stress"][k]
        f1s.append(f1_score(y, pred, average="weighted"))
        cms.append(confusion_matrix(y, pred))
        for k in Xs: stress[k].append(f1_score(y, sp[k], average="weighted"))
    cm = np.sum(cms, axis=0)
    return {
        "weighted_f1_mean": float(np.mean(f1s)), "weighted_f1_per_seed": [float(v) for v in f1s],
        "errors_per_seed": float((cm.sum() - np.trace(cm)) / seeds),
        "confusion_summed_over_seeds": cm.tolist(),
        "stress_weighted_f1": {k: float(np.mean(v)) for k, v in stress.items()},
        "stress_mean": float(np.mean([np.mean(v) for v in stress.values()])),
        "thresholds": ts,
    }


def show(name, r):
    print(f"{name:28s} wF1 {r['weighted_f1_mean']:.4f}  errors {r['errors_per_seed']:.0f}  stress-mean {r['stress_mean']:.3f} | "
          + "  ".join(f"{k} {v:.3f}" for k, v in r["stress_weighted_f1"].items()), flush=True)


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
