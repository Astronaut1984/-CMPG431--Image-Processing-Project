#!/usr/bin/env python3
"""
ali/run_pipeline.py
===================
Standard evaluation and experimentation pipeline for Traffic Sign Recognition.

Features:
- Scans input directory flat or recursively across subfolders (e.g. data_set/0, data_set/1).
- Automatically saves outputs to an auto-incrementing directory: ali/results/result_1, result_2, etc.
- In-memory prediction using the current model and preprocessing chain.
- Automatic evaluation against ground truth if labels can be inferred from folders or filenames.
- Generates predictions.csv, metrics.txt, and prints a terminal summary report.
"""

import argparse
import pathlib
import sys
import numpy as np
import cv2
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix

# Add workspace root to sys.path so we can import model and predict utilities
SCRIPT_DIR = pathlib.Path(__file__).resolve().parent
ROOT_DIR = SCRIPT_DIR.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import predict

CLASS_NAMES = {
    0: "Speed Limit 20",
    1: "Speed Limit 30",
    2: "No Heavy Trucks",
    3: "Priority at Intersection",
    4: "Go Straight",
}

PREFIX_TO_CLASS = {
    "00000": 0,
    "00001": 1,
    "00010": 2,
    "00011": 3,
    "00035": 4,
}


def get_next_result_dir(base_dir: pathlib.Path) -> tuple[pathlib.Path, int]:
    """Finds the next auto-incremented result folder (e.g., result_1 -> result_2)."""
    base_dir.mkdir(parents=True, exist_ok=True)
    existing_indices = []
    for item in base_dir.iterdir():
        if item.is_dir() and item.name.startswith("result_"):
            parts = item.name.split("_")
            if len(parts) >= 2 and parts[1].isdigit():
                existing_indices.append(int(parts[1]))
    next_idx = max(existing_indices, default=0) + 1
    result_dir = base_dir / f"result_{next_idx}"
    result_dir.mkdir(parents=True, exist_ok=True)
    return result_dir, next_idx


def find_image_files(input_dir: pathlib.Path) -> list[pathlib.Path]:
    """Finds all PNG image files directly or recursively within subdirectories."""
    if not input_dir.is_dir():
        raise FileNotFoundError(f"Input directory does not exist: {input_dir}")

    # Check direct files first
    direct_files = [p for p in input_dir.iterdir() if p.is_file() and p.name.lower().endswith(".png")]
    if direct_files:
        return sorted(direct_files)

    # Check recursively across subdirectories (e.g. data_set/0, data_set/1)
    recursive_files = [
        p for p in input_dir.rglob("*.png")
        if p.is_file() and not any(part.startswith(".") for part in p.parts)
    ]
    return sorted(recursive_files)


def infer_ground_truth(file_path: pathlib.Path) -> int | None:
    """Attempts to infer true class label from parent folder name or filename prefix."""
    # 1. From parent folder name if it is 0-4
    if file_path.parent.name.isdigit():
        val = int(file_path.parent.name)
        if 0 <= val <= 4:
            return val

    # 2. From GTSRB filename prefix (e.g. 00010_00001_00009.png -> Class 2)
    prefix = file_path.name[:5]
    if prefix in PREFIX_TO_CLASS:
        return PREFIX_TO_CLASS[prefix]

    return None


def run_pipeline(input_dir: pathlib.Path, output_csv: pathlib.Path | None = None) -> tuple[pathlib.Path, pd.DataFrame]:
    """Executes the prediction pipeline over all images and evaluates if ground truth is available."""
    files = find_image_files(input_dir)
    if not files:
        raise ValueError(f"No PNG images found in {input_dir}")

    # Setup output directory
    if output_csv is not None:
        csv_path = pathlib.Path(output_csv).resolve()
        result_dir = csv_path.parent
        result_dir.mkdir(parents=True, exist_ok=True)
        run_number = None
    else:
        results_base = SCRIPT_DIR / "results"
        result_dir, run_number = get_next_result_dir(results_base)
        csv_path = result_dir / "predictions.csv"

    print("=" * 70)
    print(f"Pipeline Run: {'result_' + str(run_number) if run_number else 'custom'}")
    print(f"Target Images: {len(files):,} images from {input_dir}")
    print(f"Output Directory: {result_dir}")
    print("=" * 70)

    # Load Model
    model = predict.load_model()

    predictions = []
    ground_truths = []

    for p in files:
        pred_label = int(predict.FALLBACK_LABEL)
        try:
            data = np.fromfile(str(p), dtype=np.uint8)
            img = cv2.imdecode(data, cv2.IMREAD_COLOR)
            if img is not None:
                feat = np.asarray(predict.preprocess_image(img)).reshape(1, -1)
                raw_pred = str(model.predict(feat)[0])
                pred_label = int(predict.LABEL_MAP.get(raw_pred, predict.FALLBACK_LABEL))
        except Exception:
            pred_label = int(predict.FALLBACK_LABEL)

        predictions.append(pred_label)
        ground_truths.append(infer_ground_truth(p))

    # Write predictions.csv according to submission contract
    df_out = pd.DataFrame({
        "file_name": [p.name for p in files],
        "class": predictions,
    })
    df_out.to_csv(csv_path, index=False)
    print(f"Wrote predictions for {len(df_out):,} images -> {csv_path}")

    # Evaluation if ground truth is present
    has_truth = all(gt is not None for gt in ground_truths)
    if has_truth:
        y_true = np.array(ground_truths, dtype=int)
        y_pred = np.array(predictions, dtype=int)

        acc = accuracy_score(y_true, y_pred)
        weighted_f1 = f1_score(y_true, y_pred, average="weighted", zero_division=0)
        macro_f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)
        cm = confusion_matrix(y_true, y_pred, labels=[0, 1, 2, 3, 4])
        cls_rep = classification_report(
            y_true, y_pred,
            labels=[0, 1, 2, 3, 4],
            target_names=[f"Class {i} ({CLASS_NAMES[i]})" for i in range(5)],
            digits=4,
            zero_division=0,
        )

        report_lines = [
            f"Pipeline Evaluation Report - {result_dir.name}",
            "=" * 70,
            f"Total Evaluated Images: {len(y_true):,}",
            f"Overall Accuracy:       {acc * 100:.2f}% ({np.sum(y_true == y_pred):,} / {len(y_true):,})",
            f"Weighted F1 Score:      {weighted_f1:.4f}  (Main Competition Metric)",
            f"Macro F1 Score:         {macro_f1:.4f}",
            "-" * 70,
            "Per-Class Performance:",
            str(cls_rep),
            "-" * 70,
            "Confusion Matrix (Rows = True Class, Cols = Predicted Class):",
            f"{'':<12} " + " ".join(f"Pred_{i:<5}" for i in range(5)),
        ]
        for i in range(5):
            row_str = f"True_{i:<7} " + " ".join(f"{cm[i, j]:<10}" for j in range(5))
            report_lines.append(row_str)

        report_content = "\n".join(report_lines)

        # Print to terminal
        print("\n" + report_content)

        # Save metrics to result folder
        report_path = result_dir / "report.txt"
        with open(report_path, "w", encoding="utf-8") as rf:
            rf.write(report_content + "\n")
        print(f"\nDetailed evaluation report saved -> {report_path}")

    print("=" * 70)
    return result_dir, df_out


def main():
    parser = argparse.ArgumentParser(
        description="Standardized Prediction & Evaluation Pipeline for Traffic Sign Recognition"
    )
    parser.add_argument(
        "--input-dir",
        type=str,
        default="data_set",
        help="Folder containing images or class subfolders (default: data_set)",
    )
    parser.add_argument(
        "--output-csv",
        type=str,
        default=None,
        help="Optional custom output CSV path. If omitted, auto-creates ali/results/result_<N>/",
    )
    args = parser.parse_args()

    input_path = pathlib.Path(args.input_dir)
    output_path = pathlib.Path(args.output_csv) if args.output_csv else None

    run_pipeline(input_path, output_path)


if __name__ == "__main__":
    main()
