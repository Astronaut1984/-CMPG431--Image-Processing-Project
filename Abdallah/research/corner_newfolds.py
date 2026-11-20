"""corner_newfolds.py - the new-folds baseline (baseline_newfolds.py) plus one corner copy per
training photo (idea 1: sign shrunk 0.55-0.9 and moved toward a corner or edge, empty area filled
with replicate / mirror / blur, research/offcentre.corner_copies). Corner copies are appended
after train.py's rows, so they also train the 20/30 specialist. Locked test not used.

    py -3.13 -m research.corner_newfolds --data ../Training_Set
"""
import sys

import numpy as np

import train as T
from pipeline.features import digit_features, stage1_features
from pipeline.training import extract
from research import baseline_newfolds as B
from research import offcentre as O

_plain_rows = T.training_rows


def training_rows_with_corners(images, y, groups):
    X1, X2, Y, G = _plain_rows(images, y, groups)
    cimgs, _ = O.corner_copies(images, y, O.TRAIN_FILLS)
    return (np.vstack([X1, extract(cimgs, stage1_features)]), np.vstack([X2, extract(cimgs, digit_features)]),
            np.concatenate([Y, y]), np.concatenate([G, groups]))


def main():
    T.training_rows = training_rows_with_corners
    data = sys.argv[sys.argv.index("--data") + 1]
    sys.argv = [sys.argv[0], "--data", data, "--out", str(B.HERE / "results" / "newfolds_corner.json")]
    B.main()


if __name__ == "__main__":
    main()
