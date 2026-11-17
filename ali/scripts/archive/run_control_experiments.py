"""
================================================================================
SCRIPT: ali/scripts/run_control_experiments.py
================================================================================

Role & Purpose:
    Systematic Controlled Exploration of ControlPanel Vision Parameters:
    - Canonical Canvas Sizes: (48, 48) vs (64, 64) vs (36, 36)
    - Preprocessing Modes: Baseline vs Adaptive vs Global
    - Feature Algorithms & Parameters:
        • HOG Orientations: Signed (18 bins) vs Unsigned (9 bins)
        • HOG Cell Size: (6, 6) vs (4, 4)
        • Color Histogram Quantization: (8, 8, 8) vs (16, 8, 8) in HSV
        • LBP Texture Grid: (4, 4) vs (6, 6)
    - Classifier Architectures: CatBoost GPU vs XGBoost GPU vs Linear SVM vs GPU Ensemble

Evaluation Partition:
    GTSRB Split 1 Held-Out Test Manifest (1,050 frames, 0% Data Leakage).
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

from ali.src.config import CanonicalConfig, ClassifierType, ControlPanel, FeatureConfig, ModelConfig, PipelineMode
from ali.src.features import CombinedFeatureExtractor, extract_all_cached
from ali.src.foundations import CanonicalNormalizer
from ali.src.models import build_classifier, evaluate_model
from ali.src.preprocessing import preprocess_image

CLASS_NAMES = ["Speed 20", "Speed 30", "No Trucks", "Danger", "Ahead Only"]


def load_manifests():
    df_train = pd.read_csv(REPO_ROOT / "ali" / "splits" / "split_1" / "fold_1_train.csv")
    train_paths = [REPO_ROOT / p for p in df_train["filepath"]]
    train_labels = df_train["label"].tolist()

    df_test = pd.read_csv(REPO_ROOT / "ali" / "splits" / "split_1" / "test.csv")
    test_paths = [REPO_ROOT / p for p in df_test["filepath"]]
    test_labels = df_test["label"].tolist()

    return train_paths, train_labels, test_paths, test_labels, df_test


def build_experiment_configs():
    cfgs = []

    # 1. Champion Control
    cp_base = ControlPanel()
    cp_base.mode = PipelineMode.BASELINE
    cp_base.features.use_lbp = True
    cp_base.model.classifier_type = ClassifierType.CATBOOST
    cfgs.append({
        "id": "1_Champion_Control",
        "category": "Baseline",
        "name": "Champion Baseline 48x48 (Signed HOG 6x6, HSV 8x8x8, Shape, LBP 4x4, CatBoost GPU)",
        "cp": cp_base
    })

    # 2. Mode: Adaptive
    cp_adapt = ControlPanel.from_dict(cp_base.to_dict())
    cp_adapt.mode = PipelineMode.ADAPTIVE
    cfgs.append({
        "id": "2_Mode_Adaptive",
        "category": "Preprocessing",
        "name": "Adaptive Clinical Preprocessing (Targeted cures for shadow/glare/noise)",
        "cp": cp_adapt
    })

    # 3. Mode: Global
    cp_glob = ControlPanel.from_dict(cp_base.to_dict())
    cp_glob.mode = PipelineMode.GLOBAL
    cfgs.append({
        "id": "3_Mode_Global",
        "category": "Preprocessing",
        "name": "Global Preprocessing (Uniform CLAHE + Bilateral Filtering)",
        "cp": cp_glob
    })

    # 4. Canvas Size: 64x64 (High-DPI)
    cp_64 = ControlPanel.from_dict(cp_base.to_dict())
    cp_64.canonical.target_size = (64, 64)
    cp_64.features.hog_cell_size = (8, 8)
    cfgs.append({
        "id": "4_Canvas_64x64",
        "category": "Canvas Size",
        "name": "High-DPI Canvas 64x64 px (Cell 8x8, preserves 49 blocks)",
        "cp": cp_64
    })

    # 5. Canvas Size: 36x36 (Compact)
    cp_36 = ControlPanel.from_dict(cp_base.to_dict())
    cp_36.canonical.target_size = (36, 36)
    cp_36.features.hog_cell_size = (6, 6)
    cfgs.append({
        "id": "5_Canvas_36x36",
        "category": "Canvas Size",
        "name": "Compact Canvas 36x36 px (Cell 6x6, 25 blocks)",
        "cp": cp_36
    })

    # 6. HOG Orientation: Unsigned (9 bins, 180 deg)
    cp_unsign = ControlPanel.from_dict(cp_base.to_dict())
    cp_unsign.features.signed_hog = False
    cfgs.append({
        "id": "6_HOG_Unsigned",
        "category": "HOG Feature",
        "name": "Unsigned HOG (9 bins, 0-180 deg, contrast-insensitive)",
        "cp": cp_unsign
    })

    # 7. HOG Cell: Fine 4x4 Cells
    cp_cell4 = ControlPanel.from_dict(cp_base.to_dict())
    cp_cell4.features.hog_cell_size = (4, 4)
    cfgs.append({
        "id": "7_HOG_Cell4x4",
        "category": "HOG Feature",
        "name": "Fine Micro-Cell HOG 4x4 px (121 blocks, 8,712 HOG dims)",
        "cp": cp_cell4
    })

    # 8. Color Histogram: 16x8x8 Bins (High Hue Resolution)
    cp_hue16 = ControlPanel.from_dict(cp_base.to_dict())
    cp_hue16.features.color_hist_bins = (16, 8, 8)
    cfgs.append({
        "id": "8_Color_Hue16",
        "category": "Color Feature",
        "name": "High-Resolution Hue Histogram 16x8x8 Bins (1,024 color dims)",
        "cp": cp_hue16
    })

    # 9. LBP Texture: Fine Grid 6x6
    cp_lbp6 = ControlPanel.from_dict(cp_base.to_dict())
    cp_lbp6.features.lbp_grid = (6, 6)
    cfgs.append({
        "id": "9_LBP_Grid6x6",
        "category": "Texture Feature",
        "name": "Dense LBP Texture Grid 6x6 (36 cells * 59 = 2,124 dims)",
        "cp": cp_lbp6
    })

    # 10. Classifier: Linear SVM (Primal Balanced)
    cp_svm = ControlPanel.from_dict(cp_base.to_dict())
    cp_svm.model.classifier_type = ClassifierType.LINEAR_SVM
    cfgs.append({
        "id": "10_Clf_LinearSVM",
        "category": "Classifier Architecture",
        "name": "Linear SVM (Primal solver, dual=False, C=0.1, balanced)",
        "cp": cp_svm
    })

    # 11. Classifier: XGBoost GPU (Balanced)
    cp_xgb = ControlPanel.from_dict(cp_base.to_dict())
    cp_xgb.model.classifier_type = ClassifierType.XGBOOST
    cfgs.append({
        "id": "11_Clf_XGBoost",
        "category": "Classifier Architecture",
        "name": "XGBoost GPU (400 trees, depth 6, balanced sample weights)",
        "cp": cp_xgb
    })

    # 12. Classifier: Tri-Model GPU Ensemble
    cp_ens = ControlPanel.from_dict(cp_base.to_dict())
    cp_ens.model.classifier_type = ClassifierType.GPU_ENSEMBLE
    cfgs.append({
        "id": "12_Clf_GPU_Ensemble",
        "category": "Classifier Architecture",
        "name": "Tri-Model Soft Voting GPU Ensemble (50% XGB + 30% SVM + 20% CB)",
        "cp": cp_ens
    })

    return cfgs


def run_all_control_experiments():
    print(f"\n{'='*88}")
    print("🎛️ CONTROLPANEL MULTI-PARAMETER SYSTEMATIC EXPERIMENT SUITE")
    print("   Exploring Canvas Sizes, Preprocessing Modes, Feature Encodings & Classifiers")
    print("   Hardware Accelerated via NVIDIA GeForce RTX 4050 Laptop GPU")
    print(f"{'='*88}\n")

    train_paths, train_labels, test_paths, test_labels, df_test = load_manifests()
    print(f"Dataset Manifests: Train={len(train_paths)} frames, Test={len(test_paths)} frames\n")

    configs = build_experiment_configs()
    results = []

    for exp in configs:
        eid = exp["id"]
        cat = exp["category"]
        name = exp["name"]
        cp = exp["cp"]

        print(f"{'─'*88}")
        print(f"🚀 EXECUTING [{eid}] ({cat}): {name}")
        print(f"   Canvas: {cp.canonical.target_size} | Mode: {cp.mode.value} | Feat Dim: {cp.features.expected_total_dim()} dims | Clf: {cp.model.classifier_type.value}")
        print(f"{'─'*88}")

        norm = CanonicalNormalizer(cp.canonical)
        ext = CombinedFeatureExtractor(cp)

        # 1. Feature Extraction (Train & Test)
        t0 = time.time()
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

        t0 = time.time()
        X_test, y_test = extract_all_cached(
            file_paths=test_paths,
            extractor=ext,
            config=cp,
            labels=test_labels,
            preprocessor=preprocess_image,
            normalizer=norm,
            cache_dir=REPO_ROOT / "ali" / ".cache" / "features"
        )
        t_feat_test = time.time() - t0

        # 2. Build Pipeline and Fit
        t0 = time.time()
        pipe = build_classifier(cp)
        pipe.fit(X_train, y_train)
        t_fit = time.time() - t0

        # 3. Predict & Evaluate
        y_pred = pipe.predict(X_test)
        y_pred = np.asarray(y_pred).ravel()

        metrics = evaluate_model(pipe, X_test, y_test)
        rep = metrics.report_dict
        cm = metrics.confusion_matrix

        acc = float(metrics.accuracy)
        macro_f1 = float(metrics.f1_macro)
        c0_rec = float(rep["Class 0 (Speed 20)"]["recall"])
        c0_prec = float(rep["Class 0 (Speed 20)"]["precision"])
        c0_f1 = float(rep["Class 0 (Speed 20)"]["f1-score"])
        n_errors = int(np.sum(y_pred != np.asarray(y_test).ravel()))

        print(f"  ✓ [{eid}] Results: Acc={acc*100:6.2f}% | Macro-F1={macro_f1*100:6.2f}% | C0 Rec={c0_rec*100:5.1f}% | C0 Prec={c0_prec*100:5.1f}% | Errors={n_errors:2d} (Train: {t_fit:.1f}s)")

        results.append({
            "id": eid,
            "category": cat,
            "name": name,
            "canvas_size": list(cp.canonical.target_size),
            "mode": cp.mode.value,
            "feature_dim": cp.features.expected_total_dim(),
            "classifier": cp.model.classifier_type.value,
            "accuracy": round(acc, 4),
            "macro_f1": round(macro_f1, 4),
            "c0_recall": round(c0_rec, 4),
            "c0_precision": round(c0_prec, 4),
            "c0_f1": round(c0_f1, 4),
            "errors": n_errors,
            "fit_time_sec": round(t_fit, 2),
            "confusion_matrix": cm.tolist()
        })

    # Save to JSON
    out_path = REPO_ROOT / "ali" / "results" / "control_panel_experiments_results.json"
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)

    df_res = pd.DataFrame(results)
    print(f"\n{'='*98}")
    print("🏆 CONTROLPANEL PARAMETER EXPLORATION MASTER LEADERBOARD (SPLIT 1)")
    print(f"{'='*98}")
    print(f"{'Exp ID':<22} | {'Category':<16} | {'Accuracy':<9} | {'Macro-F1':<9} | {'C0 Rec':<7} | {'C0 Prec':<8} | {'Errors':<7} | {'Dim':<5}")
    print(f"{'-'*22}-+-{'-'*16}-+-{'-'*9}-+-{'-'*9}-+-{'-'*7}-+-{'-'*8}-+-{'-'*7}-+-{'-'*5}")
    for _, r in df_res.iterrows():
        print(f"{r['id']:<22} | {r['category']:<16} | {r['accuracy']*100:6.2f}%  | {r['macro_f1']*100:6.2f}%  | {r['c0_recall']*100:5.1f}% | {r['c0_precision']*100:5.1f}%  | {r['errors']:2d}/1050 | {r['feature_dim']:5d}")
    print(f"{'='*98}")
    print(f"Results saved to: {out_path}\n")


if __name__ == "__main__":
    run_all_control_experiments()

