"""Dataset loading. Only knows about files, labels and the split manifest."""

import csv
from pathlib import Path

import numpy as np

from .config import SPLIT_CSV, TRAIN_DIR

VALID_SPLITS = ("train", "holdout", "all")


def scan_dataset(train_dir: Path = TRAIN_DIR):
    """Scan the image folder. Returns (relative posix paths, labels).

    TODO: adapt to the real layout of Training_Set. This assumes one sub-folder
    per class, named by its integer label (0..4). If labels come from a CSV
    instead, read it here and keep the same return signature.
    """
    rel_paths, labels = [], []
    for class_dir in sorted(p for p in train_dir.iterdir() if p.is_dir()):
        for img_path in sorted(class_dir.glob("*.png")):  # brief: only .png
            rel_paths.append(img_path.relative_to(train_dir).as_posix())
            labels.append(int(class_dir.name))
    return np.array(rel_paths), np.array(labels)


def load_dataset(split: str = "train", train_dir: Path = TRAIN_DIR):
    """Return (absolute paths, labels) for 'train', 'holdout' or 'all'.

    'train' / 'holdout' come from split.csv (created once by `python -m src.make_split`).
    'all' ignores the manifest and uses every image (for the final refit).
    """
    if split not in VALID_SPLITS:
        raise ValueError(f"split must be one of {VALID_SPLITS}, got {split!r}")

    if split == "all":
        rel, y = scan_dataset(train_dir)
    else:
        if not SPLIT_CSV.exists():
            raise FileNotFoundError(
                f"{SPLIT_CSV} not found. Run `python -m src.make_split` first."
            )
        rel, labels = [], []
        with open(SPLIT_CSV, newline="") as fh:
            for row in csv.DictReader(fh):
                if row["split"] == split:
                    rel.append(row["path"])
                    labels.append(int(row["label"]))
        rel, y = np.array(rel), np.array(labels)

    paths = np.array([str(train_dir / r) for r in rel])
    return paths, y


def get_groups(paths):
    """Optional: group id per image (same physical sign / near-duplicates).

    Return None until the EDA notebook shows duplicates exist. If you return an
    array, make_split.py and train.py switch to group-aware splitting.
    """
    return None
