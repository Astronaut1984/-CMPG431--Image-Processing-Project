"""
training.py — helpers train.py needs.

    build_copies()      the M2 training copies (homemade + TA-style damage), made once from the originals
    build_augmented()   the older copies (pipeline F, before 10 Dec)
    extract()           one feature function over many images, in parallel
"""

import numpy as np
from joblib import Parallel, delayed

from . import augment as A
from .ta_damage import ta_more
from .config import K_DEFECT, K_RARE


def build_copies(images, y):
    """Return (source index, image, kind) for every extra training image of M2.

    - signs other than Speed 20: 1 copy with one homemade defect (augment.homemade_defect), kind "defect"
    - Speed 20: 10 shifted / rotated / re-lit copies (kind "rare"); no homemade copy
    - every photo: 1 copy with more TA-style damage (ta_damage.ta_more), kind "ta"
    - Speed 20: 2 more TA-style copies, each on its own shifted copy, kind "rare"
    Members that skip "rare" rows (the QDA) then see Speed 20 and Speed 30 with the same amount of
    damage, so damage alone never means "20". The source index keeps each copy on its sign's side of a split.
    """
    rng_h, rng_t = np.random.default_rng(0), np.random.default_rng(7)
    src, out, kind = [], [], []
    for i, (im, lab) in enumerate(zip(images, y)):
        if lab == 0:
            for _ in range(K_RARE):
                src.append(i); out.append(A.jitter(im, rng_h)); kind.append("rare")
        else:
            src.append(i); out.append(A.homemade_defect(im, rng_h)); kind.append("defect")
    for i, (im, lab) in enumerate(zip(images, y)):
        src.append(i); out.append(ta_more(im, rng_t)); kind.append("ta")
        if lab == 0:
            for _ in range(2):
                src.append(i); out.append(ta_more(A.jitter(im, rng_t), rng_t)); kind.append("rare")
    return np.array(src), out, np.array(kind)


def build_augmented(images, y, k_rare=K_RARE, k_defect=K_DEFECT, seed=0, defect_fn=A.training_defect):
    """Return (source index, image, kind) for every extra training image.

    - k_rare jittered copies of each Speed 20 image (kind "rare"): only 7 real signs exist.
    - k_defect copies of EVERY image with one random defect (kind "defect"), so the model
      has seen occluders, glare, blur, low resolution, noise, darkness and uneven light.
      defect_fn=augment.corrupt gives the pre-round-4 recipe (kept to reproduce
      older results).
    The source index lets cross-validation keep each copy on its original's side of a split.
    """
    rng = np.random.default_rng(seed)
    src, out, kind = [], [], []
    for i, (im, lab) in enumerate(zip(images, y)):
        for _ in range(k_rare if lab == 0 else 0):
            src.append(i); out.append(A.jitter(im, rng)); kind.append("rare")
        for _ in range(k_defect):
            base = A.jitter(im, rng) if lab == 0 else im
            src.append(i); out.append(defect_fn(base, rng)); kind.append("defect")
    return np.array(src), out, np.array(kind)


def extract(images, feature_fn, n_jobs=8, out=None):
    """feature_fn applied to every image -> one row per image (threads; OpenCV releases the GIL)."""
    with Parallel(n_jobs=n_jobs, backend="threading", return_as="generator") as parallel:
        rows = parallel(delayed(feature_fn)(im) for im in images)
        first = next(rows)
        if out is None:
            out = np.empty((len(images), *first.shape), dtype=first.dtype)
        out[0] = first
        for i, row in enumerate(rows, 1):
            out[i] = row
    return out
