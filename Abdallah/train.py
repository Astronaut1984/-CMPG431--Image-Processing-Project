"""
train.py — train the final model on ALL labelled images and save model.joblib.

    python train.py --data "<Training Set.zip or folder>"

Uses the configuration chosen in evaluate.py (see Docs/README.md for the numbers).
"""

import argparse
import functools
import pathlib
import time

import joblib
import numpy as np

import evaluate as E
import features as F
from data import load_training_set
from model import TwoStageSignClassifier, make_svm

HERE = pathlib.Path(__file__).resolve().parent

# chosen configuration
K_RARE = 10        # extra jittered copies of each Speed 20 image
K_DEFECT = 1       # defect copies (glare, occlusion, blur, ...) of every image
C1 = C2 = 10.0
TUNE_THRESHOLD = True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", default=str(HERE / "model.joblib"))
    args = ap.parse_args()

    t0 = time.time()
    images, y, g, _ = load_training_set(args.data)
    src, aug_imgs, _ = E.build_augmented(images, y, k_rare=K_RARE, k_defect=K_DEFECT)
    all_imgs = list(images) + list(aug_imgs)
    Y = np.concatenate([y, y[src]])
    G = np.concatenate([g, g[src]])                  # copies keep their source track
    X1 = E.feats(all_imgs, F.stage1_features)
    X2 = E.feats(all_imgs, F.stage2_features)
    # multi-crop copies (12% and 18% border) of every original: grouped CV 63 -> 58 errors
    for c in (0.12, 0.18):
        X1 = np.vstack([X1, E.feats(images, functools.partial(F.stage1_features, crop=c))])
        X2 = np.vstack([X2, E.feats(images, functools.partial(F.stage2_features, crop=c))])
        Y, G = np.concatenate([Y, y]), np.concatenate([G, g])
    print(f"features for {len(Y)} images ({time.time()-t0:.0f}s)")

    threshold = 0.0
    if TUNE_THRESHOLD:
        # grouped CV over Speed 20/30 tracks -> out-of-fold stage-2 scores -> threshold
        from sklearn.model_selection import StratifiedGroupKFold
        orig01 = np.flatnonzero(np.isin(y, (0, 1)))
        cv = StratifiedGroupKFold(5, shuffle=True, random_state=0)
        sc, yy = [], []
        for tr, te in cv.split(orig01, y[orig01], g[orig01]):
            tr_tracks = set(g[orig01[tr]])
            m = np.isin(Y, (0, 1)) & np.array([t in tr_tracks for t in G])
            svm = make_svm(C2).fit(X2[m], Y[m])
            sc.append(svm.decision_function(X2[orig01[te]])); yy.append(y[orig01[te]])
        threshold = E.choose_threshold(np.concatenate(sc), np.concatenate(yy))
        print(f"stage-2 threshold {threshold:+.2f} ({time.time()-t0:.0f}s)")

    m01 = np.isin(Y, (0, 1))
    clf = TwoStageSignClassifier(C1=C1, C2=C2, threshold=threshold)
    clf.fit(X1, Y, X2[m01], Y[m01])
    joblib.dump(clf, args.out, compress=("xz", 9))
    size = pathlib.Path(args.out).stat().st_size / 1e6
    print(f"saved {args.out} ({size:.1f} MB, {time.time()-t0:.0f}s)")


if __name__ == "__main__":
    main()
