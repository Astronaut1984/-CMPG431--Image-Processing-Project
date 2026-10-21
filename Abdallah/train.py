"""
train.py — train the final model on ALL labelled images and save model.joblib.

    python train.py --data "<Training Set folder or zip>"            # writes model.joblib
    python train.py --data "<Training Set folder or zip>" --dry-run  # trains, writes nothing

Steps (about 4 minutes):
    1. load the 6,960 labelled images
    2. add training copies: Speed 20 jitter, one defect copy of every image,
       and every image again with a 12% and an 18% border crop -> 29,940 rows
    3. compute stage-1 and digit features for every row
    4. fit the Speed 20 / 30 combiner on out-of-fold scores (cross-validation by physical sign)
    5. fit both stages on everything and save (xz-compressed, about 10 MB)
Every setting comes from pipeline/config.py.
"""

import argparse
import functools
import io
import pathlib
import time

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold

from pipeline.classifier import TwoStageSignClassifier, make_svm, pair_score
from pipeline.config import COMBINER_C, MULTI_CROPS, PAIR
from pipeline.data import load_training_set
from pipeline.features import digit_features, stage1_features
from pipeline.training import build_augmented, extract

HERE = pathlib.Path(__file__).resolve().parent


def training_rows(images, y, groups):
    """Originals + augmented copies + multi-crop copies, as feature matrices.
    Every copy keeps the label and the track (group) of the image it was made from."""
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
    """5-fold cross-validation over the Speed 20 / 30 originals, split by track. In each fold,
    stage 1 and the specialist are trained without that fold's signs (or their copies) and score
    them. A logistic model then learns from these honest scores how to weigh the two."""
    orig = np.flatnonzero(np.isin(y, PAIR))                  # rows 0..6959 of X1 / X2 are the originals
    scores, is30 = [], []
    for _, te in StratifiedGroupKFold(5, shuffle=True, random_state=0).split(orig, y[orig], groups[orig]):
        keep = ~np.isin(G, groups[orig[te]])                 # every row not from the held-out signs
        stage1 = make_svm().fit(X1[keep], Y[keep])
        pair = keep & np.isin(Y, PAIR)
        stage2 = make_svm().fit(X2[pair], Y[pair])
        rows = orig[te]
        scores.append(np.c_[pair_score(stage1, X1[rows]), stage2.decision_function(X2[rows])])
        is30.append(y[rows] == PAIR[1])
    return LogisticRegression(C=COMBINER_C).fit(np.vstack(scores), np.concatenate(is30).astype(int))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", default=str(HERE / "model.joblib"))
    ap.add_argument("--dry-run", action="store_true", help="train and measure the size, write nothing")
    args = ap.parse_args()

    t0 = time.time()
    images, y, groups, _ = load_training_set(args.data)
    X1, X2, Y, G = training_rows(images, y, groups)
    print(f"features for {len(Y)} training rows ({time.time()-t0:.0f}s)")

    combiner = fit_combiner(X1, X2, Y, G, y, groups)
    w = combiner.coef_[0]
    print(f"combiner weights: stage 1 {w[0]:+.2f}, specialist {w[1]:+.2f}, bias {combiner.intercept_[0]:+.2f} "
          f"({time.time()-t0:.0f}s)")

    pair = np.isin(Y, PAIR)
    clf = TwoStageSignClassifier(combiner).fit(X1, Y, X2[pair], Y[pair])
    buf = io.BytesIO()
    joblib.dump(clf, buf, compress=("xz", 9))
    n_sv = [int(p[-1].support_.size) for p in (clf.stage1, clf.stage2)]
    print(f"support vectors {n_sv}, compressed size {buf.tell() / 1e6:.1f} MB ({time.time()-t0:.0f}s)")
    if not args.dry_run:
        pathlib.Path(args.out).write_bytes(buf.getvalue())
        print(f"saved {args.out}")


if __name__ == "__main__":
    main()
