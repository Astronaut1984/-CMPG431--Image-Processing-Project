"""
predict.py — entry point run by the autograder.

    python predict.py --input-dir <test images folder> --output-csv predictions.csv

* processes only files whose names end in .png (everything else is ignored)
* writes header `file_name,class`, one row per .png, integer labels 0-4
* never crashes on a bad image: it gets the fallback label instead
"""

import argparse
import csv
import pathlib
import sys

import cv2
import joblib
import numpy as np

SCRIPT_DIR = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))          # so joblib can import model.py / features.py

import features as F                          # noqa: E402

FALLBACK_LABEL = 1                            # most frequent class (Speed 30)


def read_image(path):
    data = np.fromfile(str(path), dtype=np.uint8)          # works with non-ASCII paths
    img = cv2.imdecode(data, cv2.IMREAD_UNCHANGED)
    if img is None or img.size == 0:
        return None
    if img.dtype != np.uint8:                               # e.g. 16-bit PNG
        img = cv2.convertScaleAbs(img, alpha=255.0 / max(int(img.max()), 1))
    return F.to_bgr(img)


def main():
    ap = argparse.ArgumentParser(description="traffic sign images -> predictions.csv")
    ap.add_argument("--input-dir", required=True)
    ap.add_argument("--output-csv", required=True)
    args = ap.parse_args()

    in_dir = pathlib.Path(args.input_dir)
    files = sorted(p for p in in_dir.iterdir() if p.is_file() and p.name.endswith(".png"))

    model = joblib.load(SCRIPT_DIR / "model.joblib")

    labels = {}
    for p in files:
        try:
            img = read_image(p)
            labels[p.name] = FALLBACK_LABEL if img is None else int(model.predict([img])[0])
        except Exception as e:                              # one bad file must not kill the run
            print(f"warning: {p.name}: {e}", file=sys.stderr)
            labels[p.name] = FALLBACK_LABEL

    with open(args.output_csv, "w", newline="", encoding="utf-8") as f:
        f.write("file_name,class\n")
        for p in files:
            f.write(f"{p.name},{labels[p.name]}\n")
    print(f"wrote {len(files)} predictions -> {args.output_csv}")


if __name__ == "__main__":
    main()
