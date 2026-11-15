"""Score the holdout through the real predict.py:  python -m src.eval_holdout

Copies holdout images into a flat folder (with unique names, since different
class folders may reuse file names), runs `python predict.py --input-dir ...
--output-csv ...` as a subprocess, then compares with the true labels.
Use sparingly: tuning against the holdout makes it an optimistic estimate.
"""

import argparse
import csv
import shutil
import subprocess
import sys

import numpy as np
from sklearn.metrics import classification_report, confusion_matrix, f1_score

from .config import CLASS_NAMES, HOLDOUT_DIR, ROOT, RESULTS_DIR
from .data import load_dataset


def main(run_name: str):
    paths, y = load_dataset("holdout")
    if len(paths) == 0:
        raise SystemExit("holdout split is empty")

    # Rebuild the flat folder: 00000.png, 00001.png, ... (order == holdout order)
    if HOLDOUT_DIR.exists():
        shutil.rmtree(HOLDOUT_DIR)
    HOLDOUT_DIR.mkdir(parents=True)
    names = [f"{i:05d}.png" for i in range(len(paths))]
    for src, name in zip(paths, names):
        shutil.copy2(src, HOLDOUT_DIR / name)
    (HOLDOUT_DIR / ".DS_Store").write_text(
        "junk"
    )  # predict.py must ignore non-.png files

    out_csv = HOLDOUT_DIR.parent / "holdout_predictions.csv"
    cmd = [
        sys.executable,
        str(ROOT / "predict.py"),
        "--input-dir",
        str(HOLDOUT_DIR),
        "--output-csv",
        str(out_csv),
    ]
    print("running:", " ".join(cmd))
    subprocess.run(
        cmd, check=True, cwd=HOLDOUT_DIR.parent
    )  # cwd != repo root, like a grader

    pred = {}
    with open(out_csv, newline="") as fh:
        for row in csv.DictReader(fh):
            pred[row["file_name"]] = int(row["class"])

    missing = [n for n in names if n not in pred]
    y_pred = np.array(
        [pred.get(n, -1) for n in names]
    )  # missing row = wrong prediction
    labels = sorted(CLASS_NAMES)
    target_names = [CLASS_NAMES[i] for i in labels]

    text = (
        f"Holdout images: {len(names)}  (missing rows: {len(missing)})\n"
        f"Weighted F1: {f1_score(y, y_pred, average='weighted', labels=labels):.4f}\n\n"
        f"{classification_report(y, y_pred, labels=labels, target_names=target_names, digits=4, zero_division=0)}\n"
        f"Confusion matrix (rows=true, cols=pred):\n{confusion_matrix(y, y_pred, labels=labels)}\n"
    )
    out_dir = RESULTS_DIR / run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "holdout_report.txt").write_text(text)
    print(text)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-name", default="result_2", help="subfolder under results/")
    args = ap.parse_args()
    main(args.run_name)
