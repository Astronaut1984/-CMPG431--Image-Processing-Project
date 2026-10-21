"""
train.py — train the final model on ALL labelled images and save model.joblib.

    python train.py --data "<Training Set.zip or folder>"            # writes model.joblib
    python train.py --data "<Training Set.zip>" --dry-run            # only reports the size

Configuration = config P3, the winner of the sweep + full-pipeline confirmation
(see Docs/README.md): signed HOG + redness HOG + LBP in stage 1, digit_v2 specialist,
PCA to 192 numbers in both stages, augmented + multi-crop training data,
stage-2 threshold picked by grouped CV.
"""

import argparse
import functools
import io
import pathlib
import time

import joblib
import numpy as np
from sklearn.model_selection import StratifiedGroupKFold

import evaluate as E
import features as F
from data import load_training_set
from model import TwoStageSignClassifier, make_svm

HERE = pathlib.Path(__file__).resolve().parent

# chosen configuration (P3)
S1, S2 = "s1_signed_lbp", "digit_v2"
K_RARE = 10          # extra jittered copies of each Speed 20 image
K_DEFECT = 1         # defect copies (glare, occlusion, blur, ...) of every image
K_TRANSPLANT = 0     # digit transplants per Speed 20 image and direction (0 = off; see augment.transplant)
MULTI_CROPS = (0.12, 0.18)
C1 = C2 = 10.0
PCA1 = PCA2 = 192
SPEC = (0, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", default=str(HERE / "model.joblib"))
    ap.add_argument("--dry-run", action="store_true", help="train and measure size, write nothing")
    args = ap.parse_args()

    t0 = time.time()
    images, y, g, _ = load_training_set(args.data)
    src, aug_imgs, _ = E.build_augmented(images, y, k_rare=K_RARE, k_defect=K_DEFECT)
    src2 = src                                        # second source track (transplant host)
    if K_TRANSPLANT:                                  # label comes from the digit's source image
        ts, ts2, timgs, _ = E.build_transplants(images, y, K_TRANSPLANT)
        src, src2, aug_imgs = np.concatenate([src, ts]), np.concatenate([src2, ts2]), aug_imgs + timgs
    f1, f2 = F.FEATURE_SETS[S1], F.FEATURE_SETS[S2]
    X1 = [E.feats(images, f1), E.feats(aug_imgs, f1)]
    X2 = [E.feats(images, f2), E.feats(aug_imgs, f2)]
    Y, G, G2 = [y, y[src]], [g, g[src]], [g, g[src2]]     # copies keep their source track(s)
    for c in MULTI_CROPS:                             # multi-crop copies of every original
        X1.append(E.feats(images, functools.partial(f1, crop=c)))
        X2.append(E.feats(images, functools.partial(f2, crop=c)))
        Y.append(y); G.append(g); G2.append(g)
    X1, X2, Y = np.vstack(X1), np.vstack(X2), np.concatenate(Y)
    G, G2 = np.concatenate(G), np.concatenate(G2)
    print(f"features for {len(Y)} training rows ({time.time()-t0:.0f}s)")

    # stage-2 threshold: grouped CV over Speed 20/30 tracks -> out-of-fold scores
    orig = np.flatnonzero(np.isin(y, SPEC))
    cv = StratifiedGroupKFold(5, shuffle=True, random_state=0)
    sc, yy = [], []
    for tr, te in cv.split(orig, y[orig], g[orig]):
        tracks = set(g[orig[tr]])
        m = np.isin(Y, SPEC) & np.array([t in tracks and t2 in tracks for t, t2 in zip(G, G2)])
        svm = make_svm(C2, pca=PCA2).fit(X2[m], Y[m])
        sc.append(svm.decision_function(X2[orig[te]])); yy.append(y[orig[te]] == SPEC[1])
    threshold = E.choose_threshold(np.concatenate(sc), np.concatenate(yy).astype(int))
    print(f"stage-2 threshold {threshold:+.2f} ({time.time()-t0:.0f}s)")

    m = np.isin(Y, SPEC)
    clf = TwoStageSignClassifier(s1=S1, s2=S2, spec=SPEC, C1=C1, C2=C2, pca1=PCA1, pca2=PCA2,
                                 threshold=threshold)
    clf.fit(X1, Y, X2[m], Y[m])
    n_sv = [int(p[-1].support_.size) for p in (clf.stage1, clf.stage2)]
    buf = io.BytesIO()
    joblib.dump(clf, buf, compress=("xz", 9))
    size = buf.tell() / 1e6
    print(f"support vectors {n_sv}, compressed size {size:.1f} MB ({time.time()-t0:.0f}s)")
    if not args.dry_run:
        pathlib.Path(args.out).write_bytes(buf.getvalue())
        print(f"saved {args.out}")
    return clf


if __name__ == "__main__":
    main()
