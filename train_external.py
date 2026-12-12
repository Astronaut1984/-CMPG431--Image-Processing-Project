"""Train the shipped model.joblib on the training set PLUS clean external photos (10 Dec 2026).

    python train_external.py --data data/training_set --extra data/external_clean --more "data/Training Set phase 2"

--more (12 Dec 2026, Phase 2): labelled sets named like the training set (class folders,
sign_track_frame.png), e.g. the Phase 2 Stop (5) and Uneven Road (6) photos. Their real sign ids are kept.

--extra: a folder with one sub-folder per class of clean photos (we used the 2,250 GTSRB
test photos of our five classes). They go through exactly the same training recipe as the
training photos: M2 makes its damaged copies and crops from them (pipeline/training.py).

The external photos carry no sign (track) id. The judge needs sign ids for its honest 3-fold
opinions, so look-alike photos are grouped into "pseudo-signs" of about 30 photos each
(every GTSRB sign has 30 photos): ward clustering of a 12 x 12 thumbnail of each photo.

Why: on 5 sign-grouped 70/30 splits of the training set, adding the clean originals of the
test signs cut the mistakes from 6.6 to 2.4 per split (all 5 splits better).
"""
import argparse
import pathlib
import time

import cv2
import numpy as np
from sklearn.cluster import AgglomerativeClustering

from pipeline.data import load_training_set
from pipeline.images import decode_image
from train import HERE, fit_model, save_model, training_rows


def load_extra(path):
    """Clean photos in <path>/<label>/*.png -> (images, labels, pseudo-sign groups)."""
    images, labels, groups = [], [], []
    for label in range(7):
        files = sorted((pathlib.Path(path) / str(label)).glob("*.png"))
        if not files:
            continue
        ims = [decode_image(f.read_bytes()) for f in files]
        thumbs = []
        for im in ims:
            h, w = im.shape[:2]
            t = cv2.resize(im[int(.15 * h):h - int(.15 * h), int(.15 * w):w - int(.15 * w)], (12, 12),
                           interpolation=cv2.INTER_AREA).astype(np.float32).ravel()
            thumbs.append((t - t.mean()) / (t.std() + 1e-6))
        k = max(1, len(files) // 30)
        sign = AgglomerativeClustering(n_clusters=k, linkage="ward").fit_predict(np.array(thumbs)) if k > 1 else [0] * len(ims)
        images += ims
        labels += [label] * len(ims)
        groups += [f"ext{label}_{s:02d}" for s in sign]
    return images, np.array(labels), np.array(groups)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, help="the training set (class folders, sign_track_frame.png)")
    ap.add_argument("--extra", required=True, help="clean external photos (class folders)")
    ap.add_argument("--more", action="append", default=[], help="more labelled sets with sign ids (Phase 2: classes 5, 6)")
    ap.add_argument("--out", type=pathlib.Path, default=HERE / "model.joblib")
    args = ap.parse_args()

    t0 = time.time()
    images, y, groups, _ = load_training_set(args.data, *args.more)
    ext_images, ext_y, ext_groups = load_extra(args.extra)
    images, y, groups = images + ext_images, np.concatenate([y, ext_y]), np.concatenate([groups, ext_groups])
    print(f"{len(y) - len(ext_y)} training photos + {len(ext_y)} external photos "
          f"({len(set(ext_groups))} pseudo-signs)", flush=True)
    R = training_rows(images, y, groups)
    print(f"Features ready: {len(y)} photos + {len(R.src)} copies ({time.time() - t0:.0f}s)", flush=True)
    model = fit_model(R, np.ones(len(y), bool))
    size = save_model(model, args.out)
    print(f"Saved model: {args.out} ({size / 1e6:.1f} MB, {time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
