"""
================================================================================
SCRIPT: ali/scripts/run_10_seeds_benchmark.py
================================================================================

Role & Purpose:
    Exhaustive Multi-Seed Benchmark across all 10 GTSRB Track-Level Splits.
    Evaluates the Champion Architecture (Run 12: Baseline + LBP, 4,992-D,
    CatBoost Balanced on NVIDIA RTX 4050 Laptop GPU) across 10 independent
    physical cluster splits (splits 1 through 10, seeds 201 through 210).

Evaluation Scope:
    - 10 Independent Splits (Disjoint Video Sequences, 0% Data Leakage)
    - 4,650 Training Samples per Split (fold_1_train.csv)
    - 1,050 Held-Out Test Samples per Split (test.csv)
    - Total Evaluations: 10,500 Held-Out Predictions
    - GPU Accelerated via NVIDIA GeForce RTX 4050 Laptop GPU (CUDA 13.4)

Output:
    - ali/results/ten_seeds_benchmark_results.json
    - ali/results/experiments/EXP_catboost_baseline_.../ (per-split telemetry)
    - ali/results/history_summary.csv (updated multi-split leaderboard)
================================================================================
"""

import json
import math
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix, f1_score, precision_score, recall_score

from ali.src.config import ClassifierType, ControlPanel, PipelineMode
from ali.src.features import CombinedFeatureExtractor, extract_all_cached
from ali.src.foundations import CanonicalNormalizer
from ali.src.models import build_classifier, evaluate_model
from ali.src.preprocessing import preprocess_image
from ali.src.tracker import ExperimentTracker

CLASS_NAMES = [
    "0 (Speed 20)",
    "1 (Speed 30)",
    "2 (No Trucks)",
    "3 (Danger)",
    "4 (Ahead Only)"
]


def run_benchmark():
    print(f"\n{'='*84}")
    print("🏆 GTSRB 10-SEED MULTI-SPLIT BENCHMARK — OPTION A CHAMPION PIPELINE")
    print("   Architecture: Baseline + LBP + Spatial Disc Color (4,998-D) | CatBoost GPU Balanced")
    print("   Hardware: NVIDIA GeForce RTX 4050 Laptop GPU (6GB VRAM, CUDA 13.4)")
    print(f"{'='*84}\n")

    # 1. Initialize Champion Configuration
    cp = ControlPanel()
    cp.mode = PipelineMode.BASELINE
    cp.features.use_lbp = True
    cp.features.signed_hog = True
    cp.features.use_spatial_disc_color = True
    cp.enable_augmentation = False
    cp.use_multiscale_hog = False
    cp.model.classifier_type = ClassifierType.CATBOOST
    cp.model.cb_iterations = 600
    cp.model.cb_depth = 6
    cp.model.cb_learning_rate = 0.05

    print(f"  Configuration Snapshot:")
    print(f"    • Pipeline Mode:         {cp.mode.value}")
    print(f"    • Feature Dimensionality: {cp.features.expected_total_dim()} dims")
    print(f"    • Classifier:            {cp.model.classifier_type.value} (Balanced, GPU)")
    print(f"    • Pipeline Signature:    {cp.get_pipeline_signature()}")
    print(f"    • Cache Directory:       ali/.cache/features\n")

    norm = CanonicalNormalizer(cp.canonical)
    ext = CombinedFeatureExtractor(cp)
    tracker = ExperimentTracker(base_dir=REPO_ROOT / "ali" / "results")

    split_results = []
    all_cms = []
    total_start_time = time.time()

    # 2. Iterate across all 10 Splits (Seeds 201 through 210)
    for split_idx in range(1, 11):
        seed = 200 + split_idx
        split_dir = REPO_ROOT / "ali" / "splits" / f"split_{split_idx}"
        train_csv = split_dir / "fold_1_train.csv"
        test_csv = split_dir / "test.csv"

        if not train_csv.is_file() or not test_csv.is_file():
            print(f"❌ Split {split_idx} files missing in {split_dir}, skipping...")
            continue

        print(f"{'─'*84}")
        print(f"📍 PROCESSING SPLIT {split_idx}/10  (Seed: {seed})")
        print(f"{'─'*84}")

        df_train = pd.read_csv(train_csv)
        df_test = pd.read_csv(test_csv)

        train_paths = [REPO_ROOT / p for p in df_train["filepath"]]
        train_labels = df_train["label"].tolist()
        test_paths = [REPO_ROOT / p for p in df_test["filepath"]]
        test_labels = df_test["label"].tolist()

        # Step A: Load / Extract Train Features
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

        # Step B: Load / Extract Test Features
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

        # Step C: Build & Train Pipeline on RTX 4050 GPU
        pipe = build_classifier(cp)
        t0 = time.time()
        pipe.fit(X_train, y_train)
        t_train = time.time() - t0

        # Step D: Predict & Evaluate on Held-Out Test Set
        t0 = time.time()
        y_pred = pipe.predict(X_test)
        y_pred = np.asarray(y_pred).ravel()
        t_infer = time.time() - t0
        latency_per_sample_ms = (t_infer / len(test_paths)) * 1000.0

        # Compute granular metrics
        metrics = evaluate_model(
            pipe, X_test, y_test,
            target_names=[
                "Class 0 (Speed 20)",
                "Class 1 (Speed 30)",
                "Class 2 (No Heavy Trucks)",
                "Class 3 (Warning Triangle)",
                "Class 4 (Ahead Only)",
            ]
        )
        rep = metrics.report_dict
        cm = metrics.confusion_matrix
        all_cms.append(cm)

        n_errors = int(np.sum(y_pred != np.asarray(y_test).ravel()))
        c0_rec = float(rep["Class 0 (Speed 20)"]["recall"])
        c0_prec = float(rep["Class 0 (Speed 20)"]["precision"])
        c0_f1 = float(rep["Class 0 (Speed 20)"]["f1-score"])

        # Log via ExperimentTracker
        cp.active_split = split_idx
        tracker.log_split_run(
            config=cp,
            split_idx=split_idx,
            metrics=metrics,
            file_paths=test_paths,
            y_true=np.asarray(y_test),
            y_pred=y_pred,
            y_prob=metrics.probabilities,
            test_df=df_test
        )

        per_split_record = {
            "split_idx": split_idx,
            "seed": seed,
            "train_samples": len(train_paths),
            "test_samples": len(test_paths),
            "accuracy": float(metrics.accuracy),
            "f1_macro": float(metrics.f1_macro),
            "f1_weighted": float(metrics.f1_weighted),
            "class0_recall": c0_rec,
            "class0_precision": c0_prec,
            "class0_f1": c0_f1,
            "class1_f1": float(rep["Class 1 (Speed 30)"]["f1-score"]),
            "class2_f1": float(rep["Class 2 (No Heavy Trucks)"]["f1-score"]),
            "class3_f1": float(rep["Class 3 (Warning Triangle)"]["f1-score"]),
            "class4_f1": float(rep["Class 4 (Ahead Only)"]["f1-score"]),
            "errors": n_errors,
            "train_time_sec": round(t_train, 2),
            "latency_ms": round(latency_per_sample_ms, 3),
            "confusion_matrix": cm.tolist()
        }
        split_results.append(per_split_record)

        print(f"  ✓ Split {split_idx:2d} (Seed {seed}) Evaluated in {t_train:.1f}s train:")
        print(f"    • Test Accuracy:    {metrics.accuracy*100:6.2f}%")
        print(f"    • Macro F1:         {metrics.f1_macro*100:6.2f}%")
        print(f"    • Speed 20 (C0) F1: {c0_f1*100:6.2f}%  (Recall: {c0_rec*100:.1f}%, Precision: {c0_prec*100:.1f}%)")
        print(f"    • Misclassifications: {n_errors} / {len(test_paths)} frames ({n_errors/len(test_paths)*100:.2f}%)")

    # 3. Compute Aggregate Statistics across 10 Seeds
    total_duration = time.time() - total_start_time
    df_res = pd.DataFrame(split_results)

    accs = df_res["accuracy"].values
    macro_f1s = df_res["f1_macro"].values
    weighted_f1s = df_res["f1_weighted"].values
    c0_f1s = df_res["class0_f1"].values
    c0_recs = df_res["class0_recall"].values
    c0_precs = df_res["class0_precision"].values
    errors = df_res["errors"].values

    # Degrees of freedom = 9, t-critical (95%) = 2.262
    t_crit_95 = 2.262
    n_splits = len(df_res)
    se_acc = np.std(accs, ddof=1) / math.sqrt(n_splits)
    se_macro = np.std(macro_f1s, ddof=1) / math.sqrt(n_splits)

    agg_cm = np.sum(np.array(all_cms), axis=0)
    total_test_samples = int(np.sum(agg_cm))
    total_correct = int(np.trace(agg_cm))
    global_acc = total_correct / total_test_samples

    # Compute global per-class metrics from aggregate confusion matrix
    global_per_class = {}
    for c in range(5):
        tp = float(agg_cm[c, c])
        fn = float(np.sum(agg_cm[c, :]) - tp)
        fp = float(np.sum(agg_cm[:, c]) - tp)
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        f1 = (2 * prec * rec) / (prec + rec) if (prec + rec) > 0 else 0.0
        support = int(np.sum(agg_cm[c, :]))
        global_per_class[f"Class {c}"] = {
            "name": CLASS_NAMES[c],
            "support": support,
            "tp": int(tp),
            "fp": int(fp),
            "fn": int(fn),
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4)
        }

    summary_stats = {
        "n_seeds": n_splits,
        "total_test_evaluations": total_test_samples,
        "global_aggregate_accuracy": round(global_acc, 4),
        "mean_accuracy": round(float(np.mean(accs)), 4),
        "std_accuracy": round(float(np.std(accs, ddof=1)), 4),
        "ci95_accuracy": [
            round(float(np.mean(accs) - t_crit_95 * se_acc), 4),
            round(float(np.mean(accs) + t_crit_95 * se_acc), 4)
        ],
        "mean_macro_f1": round(float(np.mean(macro_f1s)), 4),
        "std_macro_f1": round(float(np.std(macro_f1s, ddof=1)), 4),
        "ci95_macro_f1": [
            round(float(np.mean(macro_f1s) - t_crit_95 * se_macro), 4),
            round(float(np.mean(macro_f1s) + t_crit_95 * se_macro), 4)
        ],
        "mean_weighted_f1": round(float(np.mean(weighted_f1s)), 4),
        "std_weighted_f1": round(float(np.std(weighted_f1s, ddof=1)), 4),
        "class0_f1_mean": round(float(np.mean(c0_f1s)), 4),
        "class0_f1_std": round(float(np.std(c0_f1s, ddof=1)), 4),
        "class0_recall_mean": round(float(np.mean(c0_recs)), 4),
        "class0_recall_std": round(float(np.std(c0_recs, ddof=1)), 4),
        "class0_precision_mean": round(float(np.mean(c0_precs)), 4),
        "class0_precision_std": round(float(np.std(c0_precs, ddof=1)), 4),
        "mean_errors_per_split": round(float(np.mean(errors)), 2),
        "std_errors_per_split": round(float(np.std(errors, ddof=1)), 2),
        "min_errors": int(np.min(errors)),
        "max_errors": int(np.max(errors)),
        "total_errors_all_seeds": int(np.sum(errors)),
        "aggregate_confusion_matrix": agg_cm.tolist(),
        "global_per_class": global_per_class,
        "total_benchmark_time_sec": round(total_duration, 2)
    }

    output_payload = {
        "metadata": {
            "title": "GTSRB 10-Seed Multi-Split Benchmark Evaluation",
            "model_champion": "CatBoost (Balanced, GPU) + Baseline LBP (4,992-D)",
            "pipeline_signature": cp.get_pipeline_signature(),
            "hardware": "NVIDIA GeForce RTX 4050 Laptop GPU (CUDA 13.4, 6GB VRAM)",
            "benchmark_date": pd.Timestamp.now().isoformat(),
            "split_seeds": [200 + i for i in range(1, 11)],
            "train_set_size": 4650,
            "test_set_size": 1050,
            "total_evaluations": total_test_samples
        },
        "summary_statistics": summary_stats,
        "split_by_split_results": split_results
    }

    out_json = REPO_ROOT / "ali" / "results" / "ten_seeds_benchmark_results.json"
    with open(out_json, "w") as f:
        json.dump(output_payload, f, indent=2)

    # 4. Print Beautiful ASCII Terminal Summary
    print(f"\n{'='*84}")
    print("📊 10-SEED MULTI-SPLIT BENCHMARK SUMMARY TABLE")
    print(f"{'='*84}")
    print(f"{'Split':<7} | {'Seed':<6} | {'Accuracy':<10} | {'Macro F1':<10} | {'C0 Rec':<8} | {'C0 Prec':<8} | {'C0 F1':<8} | {'Errors':<8}")
    print(f"{'-'*7}-+-{'-'*6}-+-{'-'*10}-+-{'-'*10}-+-{'-'*8}-+-{'-'*8}-+-{'-'*8}-+-{'-'*8}")
    for r in split_results:
        print(f"Split {r['split_idx']:<1} | {r['seed']:<6} | {r['accuracy']*100:6.2f}%   | {r['f1_macro']*100:6.2f}%   | {r['class0_recall']*100:5.1f}%  | {r['class0_precision']*100:5.1f}%  | {r['class0_f1']*100:5.1f}%  | {r['errors']:2d}/1050")
    print(f"{'-'*84}")
    print(f"{'MEAN':<7} | {'-':<6} | {summary_stats['mean_accuracy']*100:6.2f}%   | {summary_stats['mean_macro_f1']*100:6.2f}%   | {summary_stats['class0_recall_mean']*100:5.1f}%  | {summary_stats['class0_precision_mean']*100:5.1f}%  | {summary_stats['class0_f1_mean']*100:5.1f}%  | {summary_stats['mean_errors_per_split']:4.1f}/1050")
    print(f"{'STD':<7} | {'-':<6} | ±{summary_stats['std_accuracy']*100:5.2f}%   | ±{summary_stats['std_macro_f1']*100:5.2f}%   | ±{summary_stats['class0_recall_std']*100:4.1f}%  | ±{summary_stats['class0_precision_std']*100:4.1f}%  | ±{summary_stats['class0_f1_std']*100:4.1f}%  | ±{summary_stats['std_errors_per_split']:3.1f}")
    print(f"{'95% CI':<7} | {'-':<6} | [{summary_stats['ci95_accuracy'][0]*100:.2f}%, {summary_stats['ci95_accuracy'][1]*100:.2f}%] | [{summary_stats['ci95_macro_f1'][0]*100:.2f}%, {summary_stats['ci95_macro_f1'][1]*100:.2f}%]")
    print(f"{'='*84}")

    print("\n📦 AGGREGATE 10,500-SAMPLE CONFUSION MATRIX (SUM OVER ALL 10 SPLITS):")
    print("      Pred:   C0      C1      C2      C3      C4    | Total True")
    print("   ─────────────────────────────────────────────────────────────")
    for r_idx in range(5):
        row_str = " ".join([f"{agg_cm[r_idx, c_idx]:6d}" for c_idx in range(5)])
        print(f"   True C{r_idx}: {row_str}  | {np.sum(agg_cm[r_idx, :]):6d}")
    print("   ─────────────────────────────────────────────────────────────")
    print(f"   Global Correct: {total_correct} / {total_test_samples} ({global_acc*100:.2f}%)")
    print(f"   Total Errors:   {summary_stats['total_errors_all_seeds']} / {total_test_samples} ({(1-global_acc)*100:.2f}%)")
    print(f"   Results saved to: {out_json}\n")


if __name__ == "__main__":
    run_benchmark()

