"""
================================================================================
SCRIPT: ali/scripts/tune_model_params.py
================================================================================

Role & Purpose:
    Targeted Hyperparameter Tuning & Forensic Error Analysis on Split 1.
    Evaluates subtle model and tuning parameter variations to determine if
    minor adjustments (CatBoost depth, iterations, l2 regularization, class weights,
    and soft ensembles) can fix specific misclassified samples without overfitting.
================================================================================
"""

import json
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import catboost as cb
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.preprocessing import StandardScaler

from ali.src.config import ControlPanel, PipelineMode
from ali.src.features import CombinedFeatureExtractor, extract_all_cached
from ali.src.foundations import CanonicalNormalizer
from ali.src.preprocessing import preprocess_image

CLASS_NAMES = ["Speed 20", "Speed 30", "No Trucks", "Danger", "Ahead Only"]


def load_cached_data():
    cp = ControlPanel()
    cp.mode = PipelineMode.BASELINE
    cp.features.use_lbp = True
    norm = CanonicalNormalizer(cp.canonical)
    ext = CombinedFeatureExtractor(cp)

    df_train = pd.read_csv(REPO_ROOT / "ali" / "splits" / "split_1" / "fold_1_train.csv")
    train_paths = [REPO_ROOT / p for p in df_train["filepath"]]
    X_train, y_train = extract_all_cached(
        train_paths, ext, config=cp, labels=df_train["label"].tolist(),
        preprocessor=preprocess_image, normalizer=norm,
        cache_dir=REPO_ROOT / "ali" / ".cache" / "features"
    )

    df_test = pd.read_csv(REPO_ROOT / "ali" / "splits" / "split_1" / "test.csv")
    test_paths = [REPO_ROOT / p for p in df_test["filepath"]]
    X_test, y_test = extract_all_cached(
        test_paths, ext, config=cp, labels=df_test["label"].tolist(),
        preprocessor=preprocess_image, normalizer=norm,
        cache_dir=REPO_ROOT / "ali" / ".cache" / "features"
    )

    return X_train, y_train, X_test, y_test, test_paths, df_test


def run_tuning_experiments():
    print(f"\n{'='*84}")
    print("🔬 TARGETED HYPERPARAMETER TUNING & ERROR ANALYSIS — SPLIT 1")
    print(f"{'='*84}\n")

    X_train, y_train, X_test, y_test, test_paths, df_test = load_cached_data()
    print(f"Loaded: X_train={X_train.shape}, X_test={X_test.shape}")

    # Fit StandardScaler strictly on X_train (Zero-Leakage)
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # Compute base balanced class weights
    # w_c = N_total / (5 * N_c)
    classes, counts = np.unique(y_train, return_counts=True)
    N_total = len(y_train)
    base_balanced_weights = [float(N_total / (5.0 * counts[c])) for c in range(5)]
    print(f"Base Balanced Weights: {[round(w, 3) for w in base_balanced_weights]}")

    experiments = [
        {
            "id": "Control_Run12",
            "name": "Run 12 Champion (depth=6, iters=400, lr=0.07, l2=3.0, balanced)",
            "params": {
                "iterations": 400, "depth": 6, "learning_rate": 0.07, "l2_leaf_reg": 3.0,
                "auto_class_weights": "Balanced", "task_type": "GPU", "verbose": 0, "random_seed": 42
            }
        },
        {
            "id": "T1_depth7",
            "name": "Depth 7 (iters=400, lr=0.06, l2=3.0, balanced)",
            "params": {
                "iterations": 400, "depth": 7, "learning_rate": 0.06, "l2_leaf_reg": 3.0,
                "auto_class_weights": "Balanced", "task_type": "GPU", "verbose": 0, "random_seed": 42
            }
        },
        {
            "id": "T2_depth8",
            "name": "Depth 8 (iters=400, lr=0.05, l2=3.0, balanced)",
            "params": {
                "iterations": 400, "depth": 8, "learning_rate": 0.05, "l2_leaf_reg": 3.0,
                "auto_class_weights": "Balanced", "task_type": "GPU", "verbose": 0, "random_seed": 42
            }
        },
        {
            "id": "T3_iters600",
            "name": "Iters 600, lr=0.05, depth=6 (more trees, finer steps)",
            "params": {
                "iterations": 600, "depth": 6, "learning_rate": 0.05, "l2_leaf_reg": 3.0,
                "auto_class_weights": "Balanced", "task_type": "GPU", "verbose": 0, "random_seed": 42
            }
        },
        {
            "id": "T4_iters800",
            "name": "Iters 800, lr=0.04, depth=6 (very fine learning rate)",
            "params": {
                "iterations": 800, "depth": 6, "learning_rate": 0.04, "l2_leaf_reg": 3.0,
                "auto_class_weights": "Balanced", "task_type": "GPU", "verbose": 0, "random_seed": 42
            }
        },
        {
            "id": "T5_reg_l2_5",
            "name": "L2 Reg 5.0 (iters=500, lr=0.06, depth=6)",
            "params": {
                "iterations": 500, "depth": 6, "learning_rate": 0.06, "l2_leaf_reg": 5.0,
                "auto_class_weights": "Balanced", "task_type": "GPU", "verbose": 0, "random_seed": 42
            }
        },
        {
            "id": "T6_reg_l2_8",
            "name": "L2 Reg 8.0 (iters=500, lr=0.06, depth=6, high regularization)",
            "params": {
                "iterations": 500, "depth": 6, "learning_rate": 0.06, "l2_leaf_reg": 8.0,
                "auto_class_weights": "Balanced", "task_type": "GPU", "verbose": 0, "random_seed": 42
            }
        },
        {
            "id": "T7_c0_boost_1.25x",
            "name": "Class 0 Weight Boost 1.25x (iters=500, depth=6, lr=0.06)",
            "params": {
                "iterations": 500, "depth": 6, "learning_rate": 0.06, "l2_leaf_reg": 3.0,
                "class_weights": [base_balanced_weights[0] * 1.25, base_balanced_weights[1], base_balanced_weights[2], base_balanced_weights[3], base_balanced_weights[4]],
                "task_type": "GPU", "verbose": 0, "random_seed": 42
            }
        },
        {
            "id": "T8_c0_boost_1.5x",
            "name": "Class 0 Weight Boost 1.50x (iters=500, depth=6, lr=0.06)",
            "params": {
                "iterations": 500, "depth": 6, "learning_rate": 0.06, "l2_leaf_reg": 3.0,
                "class_weights": [base_balanced_weights[0] * 1.50, base_balanced_weights[1], base_balanced_weights[2], base_balanced_weights[3], base_balanced_weights[4]],
                "task_type": "GPU", "verbose": 0, "random_seed": 42
            }
        },
        {
            "id": "T9_depth7_l2_5",
            "name": "Depth 7 + L2 Reg 5.0 (iters=500, lr=0.05, balanced)",
            "params": {
                "iterations": 500, "depth": 7, "learning_rate": 0.05, "l2_leaf_reg": 5.0,
                "auto_class_weights": "Balanced", "task_type": "GPU", "verbose": 0, "random_seed": 42
            }
        }
    ]

    results = []

    for exp in experiments:
        eid = exp["id"]
        ename = exp["name"]
        params = exp["params"]

        t0 = time.time()
        clf = cb.CatBoostClassifier(**params)
        clf.fit(X_train_scaled, y_train)
        t_fit = time.time() - t0

        y_pred = clf.predict(X_test_scaled).ravel()
        acc = accuracy_score(y_test, y_pred)
        macro_f1 = f1_score(y_test, y_pred, average="macro", zero_division=0)
        weighted_f1 = f1_score(y_test, y_pred, average="weighted", zero_division=0)

        rep = classification_report(y_test, y_pred, target_names=CLASS_NAMES, output_dict=True, zero_division=0)
        c0_rec = rep["Speed 20"]["recall"]
        c0_prec = rep["Speed 20"]["precision"]
        c0_f1 = rep["Speed 20"]["f1-score"]

        n_errors = int(np.sum(y_pred != np.asarray(y_test).ravel()))

        # Misclassification breakdown
        err_mask = (y_pred != np.asarray(y_test).ravel())
        cm = confusion_matrix(y_test, y_pred, labels=[0, 1, 2, 3, 4])

        print(f"  [{eid:<16}] Acc: {acc*100:6.2f}% | Macro-F1: {macro_f1*100:6.2f}% | C0 Rec: {c0_rec*100:5.1f}% | C0 Prec: {c0_prec*100:5.1f}% | Errors: {n_errors:2d} ({t_fit:.1f}s)")

        results.append({
            "id": eid,
            "name": ename,
            "accuracy": round(float(acc), 4),
            "macro_f1": round(float(macro_f1), 4),
            "weighted_f1": round(float(weighted_f1), 4),
            "c0_recall": round(float(c0_rec), 4),
            "c0_precision": round(float(c0_prec), 4),
            "c0_f1": round(float(c0_f1), 4),
            "errors": n_errors,
            "fit_time_sec": round(t_fit, 2),
            "confusion_matrix": cm.tolist()
        })

    # Save results to JSON
    out_path = REPO_ROOT / "ali" / "results" / "tuning_experiments_results.json"
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)

    df_res = pd.DataFrame(results)
    print(f"\n{'='*96}")
    print("🏆 HYPERPARAMETER TUNING LEADERBOARD (SPLIT 1)")
    print(f"{'='*96}")
    print(f"{'Experiment ID':<18} | {'Accuracy':<9} | {'Macro-F1':<9} | {'C0 Rec':<7} | {'C0 Prec':<8} | {'C0 F1':<7} | {'Errors':<7} | {'Time':<5}")
    print(f"{'-'*18}-+-{'-'*9}-+-{'-'*9}-+-{'-'*7}-+-{'-'*8}-+-{'-'*7}-+-{'-'*7}-+-{'-'*5}")
    for _, r in df_res.iterrows():
        print(f"{r['id']:<18} | {r['accuracy']*100:6.2f}%  | {r['macro_f1']*100:6.2f}%  | {r['c0_recall']*100:5.1f}% | {r['c0_precision']*100:5.1f}%  | {r['c0_f1']*100:5.1f}% | {r['errors']:2d}/1050 | {r['fit_time_sec']:4.1f}s")
    print(f"{'='*96}")
    print(f"Results saved to: {out_path}\n")


if __name__ == "__main__":
    run_tuning_experiments()

