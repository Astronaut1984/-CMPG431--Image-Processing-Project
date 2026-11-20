"""Create split.csv once:  python -m src.make_split

Stratified (and group-aware, if get_groups() returns something) train/holdout
split. Commit the CSV; never regenerate it casually, or holdout images can leak
into training. Use --force only if you accept that.
"""

import argparse
import csv
from collections import Counter

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold, train_test_split

from .config import HOLDOUT_FRAC, SEED, SPLIT_CSV, TRAIN_DIR
from .data import get_groups, scan_dataset


def main(frac: float, force: bool):
    if SPLIT_CSV.exists() and not force:
        raise SystemExit(
            f"{SPLIT_CSV} already exists. Pass --force to overwrite (not recommended)."
        )

    rel, y = scan_dataset()
    if len(rel) == 0:
        raise SystemExit(f"no .png images found under {TRAIN_DIR}")
    idx = np.arange(len(rel))
    groups = get_groups(rel)

    if groups is None:
        train_idx, hold_idx = train_test_split(
            idx, test_size=frac, stratify=y, random_state=SEED
        )
    else:
        # one fold of a group-aware stratified K-fold ~ a 1/K holdout
        k = max(2, round(1 / frac))
        sgkf = StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=SEED)
        train_idx, hold_idx = next(sgkf.split(idx, y, groups))

    is_hold = np.zeros(len(rel), dtype=bool)
    is_hold[hold_idx] = True

    with open(SPLIT_CSV, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["path", "label", "split"])
        for i in idx:
            w.writerow([rel[i], int(y[i]), "holdout" if is_hold[i] else "train"])

    print(f"wrote {SPLIT_CSV}")
    print("train  :", dict(sorted(Counter(y[~is_hold].tolist()).items())))
    print("holdout:", dict(sorted(Counter(y[is_hold].tolist()).items())))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--frac", type=float, default=HOLDOUT_FRAC, help="holdout fraction")
    ap.add_argument(
        "--force", action="store_true", help="overwrite an existing split.csv"
    )
    args = ap.parse_args()
    main(args.frac, args.force)
