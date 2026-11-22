"""Train the traffic-sign model.

    python train.py --data data/training_set --all     # the shipped model.joblib: every photo
    python train.py --data data/training_set           # evaluation: 20% of signs held out + 5 folds

--all: one model on all 6,960 photos (no score, nothing held out). This is the
model.joblib that predict.py uses.
Default (evaluation): 20% of physical signs are held out as a test set. Five-fold
grouped cross-validation uses only the remaining signs, then a model is fitted on
them and scored once on the held-out signs. Test images and their copies never
enter training. Scores go to results/train_holdout_cv.json.
"""
import argparse
import csv
import functools
import io
import json
import os
import pathlib
import shutil
import time

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedGroupKFold, train_test_split

from pipeline.classifier import TwoStageSignClassifier, make_svm, pair_score
from pipeline.config import COMBINER_C, MULTI_CROPS, PAIR
from pipeline.data import load_training_set
from pipeline.features import digit_features, stage1_features
from pipeline.training import build_augmented, extract

HERE = pathlib.Path(__file__).resolve().parent


def training_rows(images, y, groups):
    """Originals + augmented copies + multi-crop copies, as feature matrices.
    Every copy keeps the label and the track (group) of its source image."""
    src, extra, _ = build_augmented(images, y)
    X1 = [extract(images, stage1_features), extract(extra, stage1_features)]
    X2 = [extract(images, digit_features), extract(extra, digit_features)]
    Y, G = [y, y[src]], [groups, groups[src]]
    for c in MULTI_CROPS:
        X1.append(extract(images, functools.partial(stage1_features, crop=c)))
        X2.append(extract(images, functools.partial(digit_features, crop=c)))
        Y.append(y); G.append(groups)
    return np.vstack(X1), np.vstack(X2), np.concatenate(Y), np.concatenate(G)


def fit_combiner(X1, X2, Y, G, y, groups):
    """Fit the combiner on 5-fold track-grouped out-of-fold pair scores."""
    orig = np.flatnonzero(np.isin(y, PAIR))
    scores, is30 = [], []
    for _, te in StratifiedGroupKFold(5, shuffle=True, random_state=0).split(orig, y[orig], groups[orig]):
        keep = ~np.isin(G, groups[orig[te]])
        stage1 = make_svm().fit(X1[keep], Y[keep])
        pair = keep & np.isin(Y, PAIR)
        stage2 = make_svm().fit(X2[pair], Y[pair])
        rows = orig[te]
        scores.append(np.c_[pair_score(stage1, X1[rows]), stage2.decision_function(X2[rows])])
        is30.append(y[rows] == PAIR[1])
    return LogisticRegression(C=COMBINER_C).fit(np.vstack(scores), np.concatenate(is30).astype(int))


def fit_model(X1, X2, Y, G, y, groups):
    combiner = fit_combiner(X1, X2, Y, G, y, groups)
    pair = np.isin(Y, PAIR)
    return TwoStageSignClassifier(combiner).fit(X1, Y, X2[pair], Y[pair])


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
    X1, X2, Y, G = training_rows(images, y, groups)
    print(f"Training on all {len(y)} photos ({len(set(groups))} signs): {len(Y)} rows "
          f"({time.time()-t0:.0f}s)", flush=True)
    model = fit_model(X1, X2, Y, G, y, groups)
    if args.dry_run:
        print("dry run: model not saved")
        return
    size = save_model(model, args.out)
    print(f"Saved model: {args.out} ({size / 1e6:.1f} MB, {time.time()-t0:.0f}s)", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", type=pathlib.Path, default=HERE / "model.joblib")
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

    X1, X2, Y, G = training_rows(train_images, train_y, train_groups)
    assert not set(G) & set(test_tracks)
    print(f"Features ready: {len(Y)} training rows ({time.time()-t0:.0f}s)", flush=True)

    report = {
        "status": "running",
        "protocol": "Random stratified physical-sign holdout; 5-fold StratifiedGroupKFold on training only; 5-fold inner grouped combiner fitting",
        "seed": args.seed,
        "test_size_requested": args.test_size,
        "data_path": str(pathlib.Path(args.data).resolve()),
        "split": {
            "training_images": len(tr), "test_images": len(te),
            "training_tracks": sorted(train_tracks.tolist()), "test_tracks": sorted(test_tracks.tolist()),
            "training_class_counts": {str(c): int(np.count_nonzero(train_y == c)) for c in range(5)},
            "test_class_counts": {str(c): int(np.count_nonzero(y[te] == c)) for c in range(5)},
        },
        "training_rows": len(Y),
        "folds": [],
    }

    def save_results():
        if not args.dry_run:
            args.results.parent.mkdir(parents=True, exist_ok=True)
            args.results.write_text(json.dumps(report, indent=2), encoding="utf-8")

    # All learned scaling, PCA, SVM and combiner fitting happens inside each
    # fold. Precomputed augmentations are filtered by their source track.
    pred = np.empty_like(train_y)
    fold_id = np.empty(len(train_y), dtype=int)
    cv = StratifiedGroupKFold(5, shuffle=True, random_state=args.seed)
    for number, (ft, fv) in enumerate(cv.split(train_y, train_y, train_groups), 1):
        started = time.time()
        keep = np.isin(G, train_groups[ft])
        assert not set(G[keep]) & set(train_groups[fv])
        print(f"CV fold {number}/5: {len(ft)} train, {len(fv)} validation", flush=True)
        clf = fit_model(X1[keep], X2[keep], Y[keep], G[keep], train_y[ft], train_groups[ft])
        pred[fv] = clf.predict_features(X1[fv], X2[fv])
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
    model = fit_model(X1, X2, Y, G, train_y, train_groups)
    report["training_fit"] = metrics(train_y, model.predict_features(X1[:len(tr)], X2[:len(tr)]))
    test_pred = model.predict([images[i] for i in te])
    report["test"] = metrics(y[te], test_pred)
    report["test_predictions"] = [
        {"file_name": names[i], "true": int(y[i]), "predicted": int(p)}
        for i, p in zip(te, test_pred)
    ]

    buf = io.BytesIO()
    joblib.dump(model, buf, compress=("xz", 9))
    report["model_bytes"] = buf.tell()
    report["model_path"] = str(args.out.resolve())
    if not args.dry_run:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        backup = args.out.with_name(args.out.stem + "_before_holdout" + args.out.suffix)
        if args.out.exists() and not backup.exists():
            shutil.copy2(args.out, backup)
        temporary = args.out.with_suffix(args.out.suffix + ".tmp")
        temporary.write_bytes(buf.getvalue())
        os.replace(temporary, args.out)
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
        print(f"Saved model: {args.out}\nResults: {args.results}", flush=True)


if __name__ == "__main__":
    main()
