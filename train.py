"""Train the traffic-sign model (M2, 10 Dec 2026: see pipeline/m2.py).

    python train.py --data data/training_set --all     # the shipped model.joblib: every photo
    python train.py --data data/training_set           # evaluation: 20% of signs held out + 5 folds

--all: one model on all 6,960 photos (no score, nothing held out). This is the
model.joblib that predict.py uses.
Default (evaluation): 20% of physical signs are held out as a test set. Five-fold
grouped cross-validation uses only the remaining signs, then a model is fitted on
them and scored once on the held-out signs. Test images and their copies never
enter training. Scores go to results/train_holdout_cv.json; model.joblib is not touched
(pass --out to save that evaluation model somewhere).
"""
import argparse
import csv
import functools
import io
import json
import os
import pathlib
import time

import joblib
import numpy as np
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedGroupKFold, train_test_split

from pipeline.config import CROP, MULTI_CROPS, PAIR
from pipeline.data import load_training_set
from pipeline.features import pair_features, stage1_features
from pipeline.m2 import M2Classifier, Rows
from pipeline.training import build_copies, extract

HERE = pathlib.Path(__file__).resolve().parent


def training_rows(images, y, groups):
    """Feature matrices of the originals, their copies (pipeline.training.build_copies) and their 12% / 18%
    crops: stage-1 features for every row, the two Speed 20 / 30 feature sets for the Speed 20 / 30 rows.
    Every copy keeps the label and the sign (group) of its source photo."""
    src, extra, kind = build_copies(images, y)
    po = np.flatnonzero(np.isin(y, PAIR))
    pe = np.flatnonzero(np.isin(src, po))
    s1 = {"O": extract(images, stage1_features), "C": extract(extra, stage1_features),
          "K": np.vstack([extract(images, functools.partial(stage1_features, crop=c)) for c in MULTI_CROPS])}

    def pair(ims, crop):
        f = extract(ims, lambda im: np.concatenate(pair_features(im, crop=crop)))
        return f[:, :6000], f[:, 6000:]
    s2, ag = {}, {}
    s2["O"], ag["O"] = pair([images[i] for i in po], CROP)
    s2["C"], ag["C"] = pair([extra[j] for j in pe], CROP)
    K = [pair([images[i] for i in po], c) for c in MULTI_CROPS]
    s2["K"], ag["K"] = np.vstack([k[0] for k in K]), np.vstack([k[1] for k in K])
    return Rows(y, groups, src, kind, s1, s2, ag)


def fit_model(R, mask):
    return M2Classifier().fit(R, mask, log=lambda m: print("  " + m, flush=True))


def metrics(y, pred):
    return {
        "accuracy": float(accuracy_score(y, pred)),
        "weighted_f1": float(f1_score(y, pred, average="weighted")),
        "macro_f1": float(f1_score(y, pred, average="macro")),
        "errors": int(np.count_nonzero(y != pred)),
        "n_images": len(y),
        "confusion_matrix": confusion_matrix(y, pred, labels=range(5)).tolist(),
        "per_class": classification_report(y, pred, labels=range(5), output_dict=True, zero_division=0),
    }


def pair_of(R, photos, images):
    """The two Speed 20 / 30 feature matrices of these original photos: precomputed for true Speed 20 / 30
    photos, computed here for the few other photos stage 1 wrongly calls 20 or 30."""
    pos = {p: i for i, p in enumerate(R.pidx)}
    f = [(R.s2["O"][pos[p]], R.ag["O"][pos[p]]) if p in pos else pair_features(images[p]) for p in photos]
    return np.stack([a for a, _ in f]), np.stack([b for _, b in f])


def save_model(model, out):
    """Compress the model (xz) and replace `out` atomically."""
    buf = io.BytesIO()
    joblib.dump(model, buf, compress=("xz", 9))
    out.parent.mkdir(parents=True, exist_ok=True)
    temporary = out.with_suffix(out.suffix + ".tmp")
    temporary.write_bytes(buf.getvalue())
    os.replace(temporary, out)
    return buf.tell()


def train_all(images, y, groups, args, t0):
    """The shipped model: every photo of every sign, no held-out test."""
    R = training_rows(images, y, groups)
    print(f"Training on all {len(y)} photos ({len(set(groups))} signs) + {len(R.src)} copies "
          f"({time.time()-t0:.0f}s)", flush=True)
    model = fit_model(R, np.ones(len(y), bool))
    if args.dry_run:
        print("dry run: model not saved")
        return
    size = save_model(model, args.out)
    print(f"Saved model: {args.out} ({size / 1e6:.1f} MB, {time.time()-t0:.0f}s)", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", type=pathlib.Path, default=None,
                    help="where to save the model (default with --all: model.joblib; without --all: not saved)")
    ap.add_argument("--results", type=pathlib.Path, default=HERE / "results/train_holdout_cv.json")
    ap.add_argument("--all", action="store_true", help="train the shipped model on every photo (no evaluation)")
    ap.add_argument("--test-size", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--dry-run", action="store_true", help="train and evaluate without writing files")
    args = ap.parse_args()
    if not 0 < args.test_size < 1:
        ap.error("--test-size must be between 0 and 1")

    t0 = time.time()
    images, y, groups, names = load_training_set(args.data)
    if args.all:
        args.out = args.out or HERE / "model.joblib"
        train_all(images, y, groups, args, t0)
        return

    # Split physical signs, stratifying their labels. All frames and copies
    # from a sign belong to the same partition. No test augmentation is made.
    tracks, first = np.unique(groups, return_index=True)
    train_tracks, test_tracks = train_test_split(
        tracks, test_size=args.test_size, stratify=y[first], random_state=args.seed
    )
    tr = np.flatnonzero(np.isin(groups, train_tracks))
    te = np.flatnonzero(np.isin(groups, test_tracks))
    assert not set(groups[tr]) & set(groups[te])
    train_images = [images[i] for i in tr]
    train_y, train_groups = y[tr], groups[tr]
    print(f"Split: {len(tr)} training images ({len(train_tracks)} signs), "
          f"{len(te)} test images ({len(test_tracks)} signs); seed {args.seed}", flush=True)

    R = training_rows(train_images, train_y, train_groups)
    print(f"Features ready: {len(tr)} photos + {len(R.src)} copies ({time.time()-t0:.0f}s)", flush=True)

    report = {
        "status": "running",
        "protocol": "Random stratified physical-sign holdout; 5-fold StratifiedGroupKFold on training only; 3-fold inner grouped judge fitting",
        "seed": args.seed,
        "test_size_requested": args.test_size,
        "data_path": str(pathlib.Path(args.data).resolve()),
        "split": {
            "training_images": len(tr), "test_images": len(te),
            "training_tracks": sorted(train_tracks.tolist()), "test_tracks": sorted(test_tracks.tolist()),
            "training_class_counts": {str(c): int(np.count_nonzero(train_y == c)) for c in range(5)},
            "test_class_counts": {str(c): int(np.count_nonzero(y[te] == c)) for c in range(5)},
        },
        "training_copies": len(R.src),
        "folds": [],
    }

    def save_results():
        if not args.dry_run:
            args.results.parent.mkdir(parents=True, exist_ok=True)
            args.results.write_text(json.dumps(report, indent=2), encoding="utf-8")

    # All learned scaling, PCA, classifiers and the judge are fitted inside each
    # fold. Precomputed copies are filtered by their source sign.
    pred = np.empty_like(train_y)
    fold_id = np.empty(len(train_y), dtype=int)
    cv = StratifiedGroupKFold(5, shuffle=True, random_state=args.seed)
    for number, (ft, fv) in enumerate(cv.split(train_y, train_y, train_groups), 1):
        started = time.time()
        mask = np.zeros(len(tr), bool)
        mask[ft] = True
        assert not set(train_groups[ft]) & set(train_groups[fv])
        print(f"CV fold {number}/5: {len(ft)} train, {len(fv)} validation", flush=True)
        clf = fit_model(R, mask)
        pred[fv] = clf.predict_features(R.s1["O"][fv], lambda rows: pair_of(R, fv[rows], train_images))
        fold_id[fv] = number
        fold = {
            "fold": number, "training_images": len(ft), "validation_images": len(fv),
            "validation_tracks": sorted(set(train_groups[fv].tolist())),
            "seconds": time.time() - started, **metrics(train_y[fv], pred[fv]),
        }
        report["folds"].append(fold)
        save_results()
        print(f"Fold {number}: accuracy {fold['accuracy']:.6f}, weighted F1 "
              f"{fold['weighted_f1']:.6f}, errors {fold['errors']} ({time.time()-t0:.0f}s)", flush=True)
        del clf

    report["cross_validation"] = metrics(train_y, pred)
    report["mean_fold_accuracy"] = float(np.mean([f["accuracy"] for f in report["folds"]]))
    report["mean_fold_weighted_f1"] = float(np.mean([f["weighted_f1"] for f in report["folds"]]))
    report["validation_predictions"] = [
        {"file_name": names[i], "true": int(y[i]), "predicted": int(p), "fold": int(f)}
        for i, p, f in zip(tr, pred, fold_id)
    ]
    save_results()

    print(f"Fitting final model on {len(tr)} training images; test remains excluded", flush=True)
    model = fit_model(R, np.ones(len(tr), bool))
    report["training_fit"] = metrics(train_y, model.predict_features(R.s1["O"], lambda rows: pair_of(R, rows, train_images)))
    test_pred = model.predict([images[i] for i in te])
    report["test"] = metrics(y[te], test_pred)
    report["test_predictions"] = [
        {"file_name": names[i], "true": int(y[i]), "predicted": int(p)}
        for i, p in zip(te, test_pred)
    ]

    buf = io.BytesIO()
    joblib.dump(model, buf, compress=("xz", 9))
    report["model_bytes"] = buf.tell()
    if args.out and not args.dry_run:                   # the evaluation model is saved only when asked
        save_model(model, args.out)
        report["model_path"] = str(args.out.resolve())
    if not args.dry_run:
        csv_path = args.results.with_suffix(".predictions.csv")
        with csv_path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(["file_name", "true_class", "predicted_class", "partition", "fold"])
            for i, p, f in zip(tr, pred, fold_id):
                writer.writerow([names[i], int(y[i]), int(p), "validation", int(f)])
            for i, p in zip(te, test_pred):
                writer.writerow([names[i], int(y[i]), int(p), "test", ""])
        report["predictions_csv"] = str(csv_path.resolve())

    report["status"] = "complete"
    report["elapsed_seconds"] = time.time() - t0
    save_results()
    for key in ("cross_validation", "test"):
        value = report[key]
        print(f"{key}: accuracy {value['accuracy']:.6f}, weighted F1 "
              f"{value['weighted_f1']:.6f}, errors {value['errors']}/{value['n_images']}", flush=True)
    print(f"Mean fold weighted F1: {report['mean_fold_weighted_f1']:.6f}", flush=True)
    if not args.dry_run:
        print((f"Saved model: {args.out}\n" if args.out else "") + f"Results: {args.results}", flush=True)


if __name__ == "__main__":
    main()
