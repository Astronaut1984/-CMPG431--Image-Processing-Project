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

import argparse
import pathlib
import sys
import tempfile
import zipfile

import cv2
import joblib
import numpy as np

SCRIPT_DIR = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

import _model  # class used by the dev/test mock model; replace with your own imports


# Mapping GTSRB baseline class IDs (0, 1, 10, 11, 35) to project labels (0, 1, 2, 3, 4)
LABEL_MAP = {
    "0": "0",
    "1": "1",
    "10": "2",
    "11": "3",
    "35": "4",
    "2": "2",
    "3": "3",
    "4": "4",
}
FALLBACK_LABEL = "1"  # Majority class (Speed limit 30) fallback if processing fails


def preprocess_image(img):
    # ------------------------------------------------------------------ #
    #  <<< REPLACE THIS PLACEHOLDER WITH YOUR TEAM'S PREPROCESSING >>>   #
    #  Must return the feature vector your model.predict() expects.      #
    # ------------------------------------------------------------------ #
    resized = cv2.resize(img, (32, 32))          # 32 x 32 x 3
    normalized = resized.astype(np.float32) / 255.0
    return normalized.flatten()


def load_model():
    """Loads the trained model from direct file or model.zip."""
    # 1. Look for uncompressed model files in model/ or root
    direct_candidates = [
        p for p in (list((SCRIPT_DIR / "model").glob("*")) + list(SCRIPT_DIR.glob("*")))
        if p.is_file() and p.suffix in (".joblib", ".pkl", ".pickle")
        and "__MACOSX" not in p.parts
    ]
    if direct_candidates:
        direct_candidates.sort(key=lambda p: (len(p.parts), p.name))
        return joblib.load(str(direct_candidates[0]))

    # 2. Look inside model.zip (or any .zip archive in repo root)
    zip_candidates = [SCRIPT_DIR / "model.zip"] + list(SCRIPT_DIR.glob("*.zip"))
    for zipped in zip_candidates:
        if zipped.is_file():
            with tempfile.TemporaryDirectory() as tmp:
                with zipfile.ZipFile(zipped) as zf:
                    zf.extractall(tmp)
                root = pathlib.Path(tmp)
                cands = [
                    p for p in root.rglob("*")
                    if p.is_file() and p.suffix in (".joblib", ".pkl", ".pickle")
                    and "__MACOSX" not in p.parts
                ]
                if cands:
                    cands.sort(key=lambda p: (len(p.parts), p.name))
                    return joblib.load(str(cands[0]))

    raise FileNotFoundError("No trained model file (.joblib/.pkl/.pickle) or valid model.zip found.")


def main():
    ap = argparse.ArgumentParser(description="predict images -> predictions.csv")
    ap.add_argument("--input-dir", default="data_set",
                    help="folder with the test images to classify (default: data_set)")
    ap.add_argument("--output-csv", default=None,
                    help="path of predictions.csv. If omitted, saves to ali/results/result_<N>/predictions.csv")
    args = ap.parse_args()

    in_dir = pathlib.Path(args.input_dir)
    assert in_dir.is_dir(), f"input dir not found: {in_dir}"

    model = load_model()

    # Support flat image folders as well as nested class subfolders (e.g. data_set/0)
    files = sorted(p for p in in_dir.iterdir()
                   if p.is_file() and p.name.lower().endswith(".png"))
    if not files:
        files = sorted(p for p in in_dir.rglob("*.png")
                       if p.is_file() and not any(part.startswith(".") for part in p.parts))

    assert files, f"no .png files found in {in_dir}"

    # Determine destination CSV path
    if args.output_csv:
        out_path = pathlib.Path(args.output_csv)
        out_path.parent.mkdir(parents=True, exist_ok=True)
    else:
        results_base = SCRIPT_DIR / "ali" / "results"
        results_base.mkdir(parents=True, exist_ok=True)
        existing = [
            int(p.name.split("_")[1])
            for p in results_base.iterdir()
            if p.is_dir() and p.name.startswith("result_") and p.name.split("_")[1].isdigit()
        ]
        next_idx = max(existing, default=0) + 1
        res_dir = results_base / f"result_{next_idx}"
        res_dir.mkdir(parents=True, exist_ok=True)
        out_path = res_dir / "predictions.csv"

    with open(out_path, "w", newline="", encoding="utf-8") as f:
        f.write("file_name,class\n")
        for p in files:
            lbl = FALLBACK_LABEL
            try:
                data = np.fromfile(str(p), dtype=np.uint8)
                img = cv2.imdecode(data, cv2.IMREAD_COLOR)
                if img is not None:
                    feat = np.asarray(preprocess_image(img)).reshape(1, -1)
                    raw_pred = str(model.predict(feat)[0])
                    lbl = LABEL_MAP.get(raw_pred, FALLBACK_LABEL)
            except Exception:
                lbl = FALLBACK_LABEL
            f.write(f"{p.name},{lbl}\n")

    print(f"predict.py wrote predictions for {len(files)} images -> {out_path}")


if __name__ == "__main__":
    main()