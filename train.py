"""Train the seven-class traffic-sign model (M2: see pipeline/m2.py).

    python train.py --data OLD_ROOT --extra-data NEW_ROOT --all
    python train.py --data OLD_ROOT --extra-data NEW_ROOT --seed 42

--all: one model on all photos (no score, nothing held out). This is the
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
import json
import os
import pathlib
import time

import joblib
import numpy as np
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedGroupKFold, train_test_split

from pipeline.config import CLASS_NAMES, CROP, MULTI_CROPS, PAIR
from pipeline.data import load_training_set
from pipeline.features import pair_features, stage1_features
from pipeline.m2 import M2Classifier, Rows
from pipeline.ta_damage import ta_more
from pipeline.training import build_copies, extract

HERE = pathlib.Path(__file__).resolve().parent


def training_rows(images, y, groups):
    """Feature matrices of the originals, their copies (pipeline.training.build_copies) and their 12% / 18%
    crops: stage-1 features for every row, the two Speed 20 / 30 feature sets for the Speed 20 / 30 rows.
    Every copy keeps the label and the sign (group) of its source photo."""
    src, extra, kind = build_copies(images, y)
    po = np.flatnonzero(np.isin(y, PAIR))
    pe = np.flatnonzero(np.isin(src, po))

    def matrices(originals, copies, feature_fn):
        original = extract(originals, feature_fn)
        cropped = np.empty((len(MULTI_CROPS), *original.shape), dtype=original.dtype)
        for crop, rows in zip(MULTI_CROPS, cropped):
            extract(originals, functools.partial(feature_fn, crop=crop), out=rows)
        return {"O": original, "C": extract(copies, feature_fn),
                "K": cropped.reshape(-1, original.shape[1])}

    def pair(im, crop=CROP):
        return np.concatenate(pair_features(im, crop=crop))

    s1 = matrices(images, extra, stage1_features)
    pair_matrices = matrices([images[i] for i in po], [extra[j] for j in pe], pair)
    s2 = {key: matrix[:, :6000] for key, matrix in pair_matrices.items()}
    ag = {key: matrix[:, 6000:] for key, matrix in pair_matrices.items()}
    return Rows(y, groups, src, kind, s1, s2, ag)


def fit_model(R, mask):
    return M2Classifier().fit(R, mask, log=lambda m: print("  " + m, flush=True))


def metrics(y, pred):
    labels = list(CLASS_NAMES)
    return {
        "accuracy": float(accuracy_score(y, pred)),
        "weighted_f1": float(f1_score(y, pred, average="weighted")),
        "macro_f1": float(f1_score(y, pred, labels=labels, average="macro", zero_division=0)),
        "errors": int(np.count_nonzero(y != pred)),
        "n_images": len(y),
        "confusion_matrix": confusion_matrix(y, pred, labels=labels).tolist(),
        "per_class": classification_report(y, pred, labels=labels, output_dict=True, zero_division=0),
    }


def pair_of(R, photos, images):
    """The two Speed 20 / 30 feature matrices of these original photos: precomputed for true Speed 20 / 30
    photos, computed here for the few other photos stage 1 wrongly calls 20 or 30."""
    pos = {p: i for i, p in enumerate(R.pidx)}
    f = [(R.s2["O"][pos[p]], R.ag["O"][pos[p]]) if p in pos else pair_features(images[p]) for p in photos]
    return np.stack([a for a, _ in f]), np.stack([b for _, b in f])


def save_model(model, out):
    """Compress the model and replace `out` atomically."""
    out.parent.mkdir(parents=True, exist_ok=True)
    temporary = out.with_suffix(out.suffix + ".tmp")
    joblib.dump(model, temporary, compress=3)
    os.replace(temporary, out)
    return out.stat().st_size


def train_all(images, y, groups, args, t0):
    """The shipped model: every photo of every sign, no held-out test."""
    R = training_rows(images, y, groups)
    print(f"Training on all {len(y)} photos ({len(set(groups))} signs) + {len(R.src)} copies "
          f"({time.time()-t0:.0f}s)", flush=True)
    started = time.perf_counter()
    model = fit_model(R, np.ones(len(y), bool))
    print(f"Fit elapsed: {time.perf_counter() - started:.1f}s", flush=True)
    if args.dry_run:
        print("dry run: model not saved")
        return
    size = save_model(model, args.out)
    print(f"Saved model: {args.out} ({size / 1e6:.1f} MB, {time.time()-t0:.0f}s)", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", required=True)
    ap.add_argument("--extra-data", action="append", default=[], help="additional labelled folder or ZIP")
    ap.add_argument("--out", type=pathlib.Path, default=None,
                    help="where to save the model (default with --all: model.joblib; without --all: not saved)")
    ap.add_argument("--results", type=pathlib.Path, default=HERE / "results/train_holdout_cv.json")
    ap.add_argument("--all", action="store_true", help="train the shipped model on every photo (no evaluation)")
    ap.add_argument("--test-size", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--folds", type=int, default=5, help="number of grouped validation folds")
    ap.add_argument("--damage-test", action="store_true", help="score one additional TA-damaged copy per locked photo")
    ap.add_argument("--outside-test", type=pathlib.Path, help="also score this labelled external image folder")
    ap.add_argument("--dry-run", action="store_true", help="train and evaluate without writing files")
    args = ap.parse_args()
    if not 0 < args.test_size < 1:
        ap.error("--test-size must be between 0 and 1")
    if args.folds < 2:
        ap.error("--folds must be at least 2")

    t0 = time.time()
    images, y, groups, names = load_training_set(args.data, *args.extra_data)
    missing = sorted(set(CLASS_NAMES) - set(y))
    if missing:
        ap.error(f"missing training classes: {missing}; check --data and --extra-data")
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
        "protocol": f"Random stratified physical-sign holdout; {args.folds}-fold StratifiedGroupKFold on training only; 3-fold inner grouped judge fitting",
        "seed": args.seed,
        "test_size_requested": args.test_size,
        "data_path": str(pathlib.Path(args.data).resolve()),
        "extra_data_paths": [str(pathlib.Path(path).resolve()) for path in args.extra_data],
        "feature_seconds": time.time() - t0,
        "split": {
            "training_images": len(tr), "test_images": len(te),
            "training_tracks": sorted(train_tracks.tolist()), "test_tracks": sorted(test_tracks.tolist()),
            "training_class_counts": {str(c): int(np.count_nonzero(train_y == c)) for c in CLASS_NAMES},
            "test_class_counts": {str(c): int(np.count_nonzero(y[te] == c)) for c in CLASS_NAMES},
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
    cv = StratifiedGroupKFold(args.folds, shuffle=True, random_state=args.seed)
    for number, (ft, fv) in enumerate(cv.split(train_y, train_y, train_groups), 1):
        started = time.time()
        mask = np.zeros(len(tr), bool)
        mask[ft] = True
        assert not set(train_groups[ft]) & set(train_groups[fv])
        print(f"CV fold {number}/{args.folds}: {len(ft)} train, {len(fv)} validation", flush=True)
        clf = fit_model(R, mask)
        fit_seconds = time.time() - started
        pred[fv] = clf.predict_features(R.s1["O"][fv], lambda rows: pair_of(R, fv[rows], train_images))
        fold_id[fv] = number
        fold = {
            "fold": number, "training_images": len(ft), "validation_images": len(fv),
            "validation_tracks": sorted(set(train_groups[fv].tolist())),
            "seconds": time.time() - started, "fit_seconds": fit_seconds, **metrics(train_y[fv], pred[fv]),
        }
        report["folds"].append(fold)
        save_results()
        print(f"Fold {number}: accuracy {fold['accuracy']:.6f}, weighted F1 "
              f"{fold['weighted_f1']:.6f}, errors {fold['errors']}, fit {fit_seconds:.1f}s "
              f"({time.time()-t0:.0f}s elapsed)", flush=True)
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
    started = time.time()
    model = fit_model(R, np.ones(len(tr), bool))
    report["final_fit_seconds"] = time.time() - started
    print(f"Final fit elapsed: {report['final_fit_seconds']:.1f}s", flush=True)
    del R, train_images
    test_images = [images[i] for i in te]
    del images
    test_pred = model.predict(test_images)
    report["test"] = metrics(y[te], test_pred)
    report["test_predictions"] = [
        {"file_name": names[i], "true": int(y[i]), "predicted": int(p)}
        for i, p in zip(te, test_pred)
    ]

    if args.out and not args.dry_run:                   # the evaluation model is saved only when asked
        report["model_bytes"] = save_model(model, args.out)
        report["model_path"] = str(args.out.resolve())
    save_results()

    if args.damage_test:
        print("Scoring locked photos with extra TA-style damage", flush=True)
        damage_seed = 2026
        rng = np.random.default_rng(damage_seed)
        damaged_pred = model.predict([ta_more(im, rng) for im in test_images])
        report["damaged_test"] = {"damage_seed": damage_seed, **metrics(y[te], damaged_pred)}
        report["damaged_test_predictions"] = [
            {"file_name": names[i], "true": int(y[i]), "predicted": int(p)}
            for i, p in zip(te, damaged_pred)
        ]
        save_results()
    if args.outside_test:
        print(f"Scoring external photos: {args.outside_test}", flush=True)
        external_images, external_y, _, _ = load_training_set(args.outside_test)
        external_pred = model.predict(external_images)
        report["outside_test"] = {"data_path": str(args.outside_test.resolve()), **metrics(external_y, external_pred)}
        save_results()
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
    for key in ("cross_validation", "test", "damaged_test", "outside_test"):
        if key not in report:
            continue
        value = report[key]
        print(f"{key}: accuracy {value['accuracy']:.6f}, weighted F1 "
              f"{value['weighted_f1']:.6f}, errors {value['errors']}/{value['n_images']}", flush=True)
    print(f"Mean fold weighted F1: {report['mean_fold_weighted_f1']:.6f}", flush=True)
    if not args.dry_run:
        print((f"Saved model: {args.out}\n" if args.out else "") + f"Results: {args.results}", flush=True)


if __name__ == "__main__":
    main()
