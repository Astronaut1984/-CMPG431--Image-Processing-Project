"""
predict.py — entry point run by the autograder.

    python predict.py --input-dir <test images folder> --output-csv predictions.csv

* processes only files whose names end in .png (everything else is ignored)
* writes header `file_name,class`, one row per .png, integer labels 0-4
* never crashes on a bad image: it gets the fallback label, and the run ends
  with a warning saying how many images that happened to
"""

import argparse
import csv
import pathlib
import sys

import joblib
import numpy as np

SCRIPT_DIR = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))          # so `pipeline` imports from any working directory

from pipeline.config import FALLBACK_LABEL   # noqa: E402
from pipeline.images import decode_image     # noqa: E402


def read_image(path):
    return decode_image(np.fromfile(str(path), dtype=np.uint8))    # works with non-ASCII paths


def main():
    ap = argparse.ArgumentParser(description="traffic sign images -> predictions.csv")
    ap.add_argument("--input-dir", required=True)
    ap.add_argument("--output-csv", required=True)
    args = ap.parse_args()

    files = sorted(p for p in pathlib.Path(args.input_dir).iterdir()
                   if p.is_file() and p.name.endswith(".png"))
    model = joblib.load(SCRIPT_DIR / "model.joblib")      # pipeline.classifier.TwoStageSignClassifier

    labels, failed = {}, 0
    for p in files:
        try:
            img = read_image(p)
            if img is None:
                raise ValueError("not a readable image")
            labels[p.name] = int(model.predict([img])[0])
        except Exception as e:                              # one bad file must not kill the run
            print(f"warning: {p.name}: {e}", file=sys.stderr)
            labels[p.name] = FALLBACK_LABEL
            failed += 1
    if failed:                                              # makes a systematic failure visible
        print(f"warning: {failed} of {len(files)} images failed and got label {FALLBACK_LABEL}", file=sys.stderr)

    with open(args.output_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")              # quotes odd names like "a,b.png"
        w.writerow(["file_name", "class"])
        for p in files:
            w.writerow([p.name, labels[p.name]])
    print(f"wrote {len(files)} predictions -> {args.output_csv}")


if __name__ == "__main__":
    main()
