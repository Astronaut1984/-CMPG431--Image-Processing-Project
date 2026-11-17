"""
================================================================================
SCRIPT: ali/scripts/run_ablation_option1.py
================================================================================

Role & Purpose:
    Option 1 Ablation Study:
    Systematic Controlled Experiments on Multi-Scale HOG & Data Augmentation.
    Hardware Accelerated via NVIDIA RTX 4050 GPU (CatBoost Balanced).

    Experiments:
      - Control (Run 12 Champion): mode="baseline", use_lbp=True (4,992-D)
      - Run 13: Multi-Scale Fine HOG (5,812-D), no augmentation
      - Run 14: Symmetrical Data Augmentation (4,992-D, 2x train pool), no multiscale
      - Run 15: Combined Synergy (5,812-D + 2x train pool)

Evaluation Partition:
    100% Locked Split 1 Held-Out Test Manifest (1,050 frames).
================================================================================
"""

import json
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

from ali.src.config import ClassifierType, ControlPanel, PipelineMode
from ali.src.features import CombinedFeatureExtractor, extract_all_cached
from ali.src.foundations import CanonicalNormalizer, safe_read_image
from ali.src.models import build_classifier
from ali.src.preprocessing import preprocess_image

CLASS_NAMES = [
    "0 (Speed 20)",
    "1 (Speed 30)",
    "2 (No Trucks)",
    "3 (Danger)",
    "4 (Ahead Only)"
]


def load_manifests():
    train_csv = REPO_ROOT / "ali" / "splits" / "split_1" / "fold_1_train.csv"
    test_csv = REPO_ROOT / "ali" / "splits" / "split_1" / "test.csv"
    df_train = pd.read_csv(train_csv)
    df_test = pd.read_csv(test_csv)

    train_paths = [REPO_ROOT / p for p in df_train["filepath"]]
    train_labels = df_train["label"].tolist()

    test_paths = [REPO_ROOT / p for p in df_test["filepath"]]
    test_labels = df_test["label"].tolist()

    return (train_paths, train_labels, df_train), (test_paths, test_labels, df_test)


def run_single_experiment(run_id, title, cp, train_data, test_data):
    train_paths, train_labels, df_train = train_data
    test_paths, test_labels, df_test = test_data

    print(f"\n{'='*80}")
    print(f"🚀 EXECUTING {run_id}: {title}")
    print(f"{'='*80}")
    print(f"  Pipeline Mode:        {cp.mode.value}")
    print(f"  Multi-Scale HOG:      {cp.use_multiscale_hog}")
    print(f"  Augmentation Enabled: {cp.enable_augmentation}")
    print(f"  Expected Dim:         {cp.features.expected_total_dim()}")
    print(f"  Signature:            {cp.get_pipeline_signature()}")

    norm = CanonicalNormalizer(cp.canonical)
    ext = CombinedFeatureExtractor(cp)

    t0 = time.time()
    print(f"  [1/4] Extracting / Loading TRAIN features ({len(train_paths)} raw images)...")
    X_train, y_train = extract_all_cached(
        file_paths=train_paths,
        extractor=ext,
        config=cp,
        labels=train_labels,
        preprocessor=preprocess_image,
        normalizer=norm,
        cache_dir=REPO_ROOT / "ali" / ".cache" / "features"
    )
    t_feat_train = time.time() - t0
    print(f"        Train Matrix: shape={X_train.shape}, labels={y_train.shape} in {t_feat_train:.2f}s")

    t0 = time.time()
    print(f"  [2/4] Extracting / Loading TEST features ({len(test_paths)} test frames)...")
    # For test set, disable augmentation switch on a copy of config to preserve pure evaluation
    cp_test = ControlPanel.from_dict(cp.to_dict())
    cp_test.enable_augmentation = False

    X_test, y_test = extract_all_cached(
        file_paths=test_paths,
        extractor=ext,
        config=cp_test,
        labels=test_labels,
        preprocessor=preprocess_image,
        normalizer=norm,
        cache_dir=REPO_ROOT / "ali" / ".cache" / "features"
    )
    t_feat_test = time.time() - t0
    print(f"        Test Matrix: shape={X_test.shape} in {t_feat_test:.2f}s")

    t0 = time.time()
    print(f"  [3/4] Fitting CatBoost GPU Classifier on RTX 4050...")
    pipe = build_classifier(cp)
    pipe.fit(X_train, y_train)
    t_train = time.time() - t0
    print(f"        GPU Training finished in {t_train:.2f}s")

    t0 = time.time()
    print(f"  [4/4] Predicting on 1,050 Test Frames...")
    y_pred = np.asarray(pipe.predict(X_test)).flatten().astype(int)
    t_pred = time.time() - t0

    acc = accuracy_score(y_test, y_pred)
    macro_f1 = f1_score(y_test, y_pred, average="macro", zero_division=0)
    per_class_f1 = f1_score(y_test, y_pred, average=None, zero_division=0)
    cm = confusion_matrix(y_test, y_pred, labels=[0, 1, 2, 3, 4])

    misses = []
    for idx, (yt, yp) in enumerate(zip(y_test, y_pred)):
        if yt != yp:
            p_obj = test_paths[idx]
            misses.append({
                "file_name": p_obj.name,
                "true_class": int(yt),
                "pred_class": int(yp),
                "track_id": df_test.iloc[idx]["track_id"]
            })

    c0_recall = cm[0, 0] / float(cm[0].sum()) if cm[0].sum() > 0 else 0.0
    c0_precision = cm[0, 0] / float(cm[:, 0].sum()) if cm[:, 0].sum() > 0 else 0.0

    print(f"\n📊 RESULTS FOR {run_id}:")
    print(f"  Overall Accuracy:  {acc*100:.2f}% ({len(y_test) - len(misses)} / {len(y_test)})")
    print(f"  Macro-Averaged F1: {macro_f1*100:.2f}%")
    print(f"  Class 0 Recall:    {c0_recall*100:.2f}% ({cm[0, 0]} / {cm[0].sum()})")
    print(f"  Class 0 Precision: {c0_precision*100:.2f}%")
    print(f"  Class 0 F1 Score:  {per_class_f1[0]:.4f}")
    print(f"  Total Errors:      {len(misses)} / {len(y_test)}")
    print(f"\nConfusion Matrix (Rows=True, Cols=Pred):")
    for r in range(5):
        row_str = "  ".join(f"{cm[r, c]:>4}" for c in range(5))
        print(f"    [{row_str}]  # {CLASS_NAMES[r]}")

    return {
        "run_id": run_id,
        "title": title,
        "dim": int(X_train.shape[1]),
        "train_samples": int(X_train.shape[0]),
        "accuracy": float(acc),
        "macro_f1": float(macro_f1),
        "per_class_f1": [float(x) for x in per_class_f1],
        "c0_recall": float(c0_recall),
        "c0_precision": float(c0_precision),
        "total_errors": len(misses),
        "confusion_matrix": cm.tolist(),
        "misses": misses,
        "pipe": pipe
    }


def main():
    print("Loading GTSRB Split 1 manifests...")
    train_data, test_data = load_manifests()

    results = []

    # -------------------------------------------------------------------------
    # RUN 12 (Control / Champion Baseline)
    # -------------------------------------------------------------------------
    cp12 = ControlPanel()
    cp12.mode = PipelineMode.BASELINE
    cp12.features.use_lbp = True
    cp12.model.classifier_type = ClassifierType.CATBOOST
    cp12.enable_augmentation = False
    cp12.use_multiscale_hog = False
    r12 = run_single_experiment("Run 12 (Control)", "Baseline + LBP (4,992-D CatBoost GPU)", cp12, train_data, test_data)
    results.append(r12)

    # -------------------------------------------------------------------------
    # RUN 13: Multi-Scale Fine HOG
    # -------------------------------------------------------------------------
    cp13 = ControlPanel()
    cp13.mode = PipelineMode.BASELINE
    cp13.features.use_lbp = True
    cp13.model.classifier_type = ClassifierType.CATBOOST
    cp13.enable_augmentation = False
    cp13.use_multiscale_hog = True  # <-- The Switch!
    r13 = run_single_experiment("Run 13 (MultiScale)", "Multi-Scale Pyramid HOG (5,812-D CatBoost GPU)", cp13, train_data, test_data)
    results.append(r13)

    # -------------------------------------------------------------------------
    # RUN 14: Symmetrical Data Augmentation
    # -------------------------------------------------------------------------
    cp14 = ControlPanel()
    cp14.mode = PipelineMode.BASELINE
    cp14.features.use_lbp = True
    cp14.model.classifier_type = ClassifierType.CATBOOST
    cp14.enable_augmentation = True  # <-- The Switch!
    cp14.augmentation.copies_per_image = 1
    cp14.use_multiscale_hog = False
    r14 = run_single_experiment("Run 14 (Augmentation)", "Symmetrical Data Augmentation (4,992-D, 2x Train)", cp14, train_data, test_data)
    results.append(r14)

    # -------------------------------------------------------------------------
    # RUN 15: Combined Synergy (Multi-Scale + Augmentation)
    # -------------------------------------------------------------------------
    cp15 = ControlPanel()
    cp15.mode = PipelineMode.BASELINE
    cp15.features.use_lbp = True
    cp15.model.classifier_type = ClassifierType.CATBOOST
    cp15.enable_augmentation = True  # <-- Switch 1!
    cp15.augmentation.copies_per_image = 1
    cp15.use_multiscale_hog = True   # <-- Switch 2!
    r15 = run_single_experiment("Run 15 (Combined)", "Multi-Scale HOG + Augmentation Synergy (5,812-D, 2x Train)", cp15, train_data, test_data)
    results.append(r15)

    # -------------------------------------------------------------------------
    # Master Comparison Table
    # -------------------------------------------------------------------------
    print("\n" + "="*95)
    print("🏆 MASTER COMPARISON: OPTION 1 ABLATION LEADERBOARD")
    print("="*95)
    header = f"{'Run ID':<20} | {'Dim':<5} | {'Train N':<7} | {'Test Acc':<9} | {'Macro-F1':<9} | {'Class 0 F1':<10} | {'Class 0 Rec':<11} | {'Errors':<7}"
    print(header)
    print("-" * len(header))
    for r in results:
        row = (
            f"{r['run_id']:<20} | "
            f"{r['dim']:<5} | "
            f"{r['train_samples']:<7} | "
            f"{r['accuracy']*100:>7.2f}% | "
            f"{r['macro_f1']*100:>7.2f}% | "
            f"{r['per_class_f1'][0]:>10.4f} | "
            f"{r['c0_recall']*100:>10.1f}% | "
            f"{r['total_errors']:>3}/1050"
        )
        print(row)
    print("="*95)

    # Save results to JSON
    out_json = REPO_ROOT / "ali" / "results" / "option1_ablation_results.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    serializable = []
    for r in results:
        sc = {k: v for k, v in r.items() if k != "pipe"}
        serializable.append(sc)
    with open(out_json, "w") as f:
        json.dump(serializable, f, indent=2)
    print(f"\nPersisted detailed experiment results to: {out_json}")


if __name__ == "__main__":
    main()

