"""
predict.py  —  YOUR TEAM'S PREDICTION SCRIPT  (the ONLY file you implement)
============================================================================
Your team keeps a PRIVATE GitHub repo. At its root:
    predict.py                        <-- THIS FILE (implement the CLI below)
    Image_Processing_Grading.ipynb    <-- the grading notebook (submit as-is)
    req.txt                           <-- (optional) extra pip packages
    ... any other .py / model files your script needs

You submit ONLY the notebook: fill the TEAM cell with your team number, member
names + IDs, the repo URL and a read-only GitHub PAT (fine-grained, scope
Contents: Read on that repo). The grader clones your repo with the PAT and runs:

    python predict.py --input-dir <test images folder> --output-csv predictions.csv

predictions.csv MUST have exactly two columns:

    file_name,class

  - file_name : the image file name exactly as it appears in --input-dir
  - class     : your predicted class label (a string)

The grader never gives you the labels. It compares your predictions against
the ground truth and computes the team's Accuracy + F1.
"""

"""Autograder entry point.

    python predict.py --input-dir <folder> --output-csv predictions.csv

Uses the SAME feature code (src/features.py) and the model saved by
`python -m src.train` (model/model.joblib). Never trains or splits.
Always writes a valid CSV, even if an image or the model fails to load.
"""
import argparse
import csv
import sys
from pathlib import Path

import cv2
import joblib
import numpy as np

from src.config import CLASS_NAMES, MODEL_PATH
from src.features import extract_features

FALLBACK_LABEL = 0  # used only if an image/model fails; pick the most common class


def load_model():
    try:
        return joblib.load(MODEL_PATH)
    except Exception as e:  # keep going: a CSV beats a crash
        print(f"[predict] could not load model {MODEL_PATH}: {e}", file=sys.stderr)
        return None


def featurize(path: Path):
    """Feature vector for one image, or None if it can't be read/processed."""
    try:
        img = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError("unreadable image")
        return extract_features(img)
    except Exception as e:
        print(f"[predict] {path.name}: {e}", file=sys.stderr)
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input-dir", required=True)
    ap.add_argument("--output-csv", required=True)
    args = ap.parse_args()

    # Only .png files; sorted so the output order is deterministic.
    files = sorted(
        p
        for p in Path(args.input_dir).iterdir()
        if p.is_file() and p.name.endswith(".png")
    )

    labels = {p.name: FALLBACK_LABEL for p in files}

    model = load_model()
    if model is not None:
        feats, names = [], []
        for p in files:
            f = featurize(p)
            if f is not None:
                feats.append(f)
                names.append(p.name)
        if feats:
            try:
                preds = model.predict(np.vstack(feats))
                for name, label in zip(names, preds):
                    label = int(label)
                    if label in CLASS_NAMES:
                        labels[name] = label
            except Exception as e:
                print(f"[predict] model.predict failed: {e}", file=sys.stderr)

    out = Path(args.output_csv)
    if out.parent != Path(""):
        out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["file_name", "class"])
        for p in files:
            w.writerow([p.name, labels[p.name]])


if __name__ == "__main__":
    main()
