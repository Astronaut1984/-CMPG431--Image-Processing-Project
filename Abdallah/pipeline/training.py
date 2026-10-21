"""
training.py — helpers train.py needs (research/ reuses them too).

    build_augmented()   extra training images, made once from the originals
    extract()           one feature function over many images, in parallel
    choose_threshold()  stage-2 threshold from out-of-fold scores
"""

import numpy as np
from joblib import Parallel, delayed

from . import augment as A
from .config import K_DEFECT, K_RARE


def build_augmented(images, y, k_rare=K_RARE, k_defect=K_DEFECT, seed=0):
    """Return (source index, image, kind) for every extra training image.

    - k_rare jittered copies of each Speed 20 image (kind "rare"): only 7 real signs exist.
    - k_defect copies of EVERY image with one random defect (kind "defect"), so the model
      has seen glare, occlusion, blur, noise, darkness and uneven light.
    The source index lets cross-validation keep each copy on its original's side of a split.
    """
    rng = np.random.default_rng(seed)
    src, out, kind = [], [], []
    for i, (im, lab) in enumerate(zip(images, y)):
        for _ in range(k_rare if lab == 0 else 0):
            src.append(i); out.append(A.jitter(im, rng)); kind.append("rare")
        for _ in range(k_defect):
            base = A.jitter(im, rng) if lab == 0 else im
            src.append(i); out.append(A.corrupt(base, rng)); kind.append("defect")
    return np.array(src), out, np.array(kind)


def extract(images, feature_fn, n_jobs=10):
    """feature_fn applied to every image -> one row per image (threads; OpenCV releases the GIL)."""
    return np.stack(Parallel(n_jobs=n_jobs, backend="threading")(delayed(feature_fn)(im) for im in images))


def choose_threshold(scores, y01):
    """Stage-2 threshold with the best Speed 20 / 30 accuracy; on a tie, the one closest to 0."""
    grid = np.linspace(-1.0, 1.0, 41)
    acc = np.array([np.mean((scores >= t).astype(int) == y01) for t in grid])
    best = np.flatnonzero(acc >= acc.max() - 1e-9)
    return float(grid[best[np.argmin(np.abs(grid[best]))]])
