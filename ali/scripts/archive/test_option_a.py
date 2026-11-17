"""
================================================================================
SCRIPT: ali/scripts/test_option_a.py
================================================================================

Role & Purpose:
    Option A Rapid Validation Script:
    Evaluates Spatial Disc Color Ratio (6-D) + Pitch-Black Gamma Auto-Scaler (V < 40)
    on Split 1 to check if we can reduce errors below 12 without overfitting.
================================================================================
"""

import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import catboost as cb
import cv2
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.preprocessing import StandardScaler

from ali.src.config import ControlPanel, PipelineMode
from ali.src.features import CombinedFeatureExtractor, extract_all_cached
from ali.src.foundations import CanonicalNormalizer, safe_read_image
from ali.src.preprocessing import create_blue_mask, create_dual_red_mask

CLASS_NAMES = ["Speed 20", "Speed 30", "No Trucks", "Danger", "Ahead Only"]


def compute_spatial_disc_features(image: np.ndarray) -> np.ndarray:
    """
    Extracts 6 invariant spatial color ratios distinguishing:
    - Speed 20 / 30: Red outer ring + 0 red inner disc.
    - No Heavy Trucks: Red outer ring + RED truck in inner disc (~150 red pixels).
    - Ahead Only: Solid blue disc throughout.
    - Danger Triangle: Red triangle perimeter + white inner disc.
    """
    h, w = image.shape[:2]
    cx, cy = w // 2, h // 2
    r_total = min(w, h) // 2

    # Coordinate grids
    y, x = np.ogrid[:h, :w]
    dist_from_center = np.sqrt((x - cx) ** 2 + (y - cy) ** 2)

    # Masks for inner disc and outer ring
    inner_mask = dist_from_center <= (0.55 * r_total)
    outer_mask = (dist_from_center > (0.55 * r_total)) & (dist_from_center <= (0.95 * r_total))

    inner_area = float(np.sum(inner_mask) + 1e-6)
    outer_area = float(np.sum(outer_mask) + 1e-6)

    # Red & Blue segmentation
    red_mask = create_dual_red_mask(image)
    blue_mask = create_blue_mask(image)

    inner_red_ratio = float(np.sum((red_mask > 0) & inner_mask)) / inner_area
    outer_red_ratio = float(np.sum((red_mask > 0) & outer_mask)) / outer_area

    inner_blue_ratio = float(np.sum((blue_mask > 0) & inner_mask)) / inner_area
    outer_blue_ratio = float(np.sum((blue_mask > 0) & outer_mask)) / outer_area

    # Ring-to-disc contrast
    red_diff = outer_red_ratio - inner_red_ratio

    # Inner saturation
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    inner_sat_mean = float(np.mean(hsv[inner_mask, 1])) / 255.0 if np.sum(inner_mask) > 0 else 0.0

    return np.array([
        inner_red_ratio,
        outer_red_ratio,
        inner_blue_ratio,
        outer_blue_ratio,
        red_diff,
        inner_sat_mean
    ], dtype=np.float32)


def apply_pitch_black_gamma(image: np.ndarray, threshold: float = 40.0) -> np.ndarray:
    """
    Conservative gamma auto-scaler applied strictly to pitch-black images (mean V < 40).
    Normal images (mean V >= 40) are 100% untouched.
    """
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    mean_v = float(np.mean(hsv[:, :, 2]))

    if mean_v >= threshold:
        return image  # 100% untouched

    # Gamma lift: gamma < 1 expands dark shadow details
    gamma = max(0.40, mean_v / 50.0)
    inv_gamma = 1.0 / gamma

    # Apply strictly to V channel
    v = hsv[:, :, 2].astype(np.float32) / 255.0
    v_lifted = np.power(v, gamma) * 255.0
    hsv[:, :, 2] = np.clip(v_lifted, 0, 255).astype(np.uint8)

    return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)


def run_test():
    print(f"\n{'='*80}")
    print("🧪 TESTING OPTION A: SPATIAL DISC COLOR + CONSERVATIVE DARKNESS GAMMA")
    print(f"{'='*80}\n")

    cp = ControlPanel()
    cp.mode = PipelineMode.BASELINE
    cp.features.use_lbp = True
    norm = CanonicalNormalizer(cp.canonical)
    ext = CombinedFeatureExtractor(cp)

    df_train = pd.read_csv(REPO_ROOT / "ali" / "splits" / "split_1" / "fold_1_train.csv")
    train_paths = [REPO_ROOT / p for p in df_train["filepath"]]
    train_labels = df_train["label"].tolist()

    df_test = pd.read_csv(REPO_ROOT / "ali" / "splits" / "split_1" / "test.csv")
    test_paths = [REPO_ROOT / p for p in df_test["filepath"]]
    test_labels = df_test["label"].tolist()

    print("  [1/4] Extracting base cached features...")
    X_train_base, _ = extract_all_cached(train_paths, ext, config=cp, labels=train_labels)
    X_test_base, _ = extract_all_cached(test_paths, ext, config=cp, labels=test_labels)

    print("  [2/4] Computing 6-D spatial disc color features...")
    # Compute spatial color features on normalized images
    train_spatial = []
    for p in train_paths:
        im = safe_read_image(p)
        if im is not None:
            im = apply_pitch_black_gamma(im)
            im = norm(im)
            train_spatial.append(compute_spatial_disc_features(im))
        else:
            train_spatial.append(np.zeros(6, dtype=np.float32))

    test_spatial = []
    for p in test_paths:
        im = safe_read_image(p)
        if im is not None:
            im = apply_pitch_black_gamma(im)
            im = norm(im)
            test_spatial.append(compute_spatial_disc_features(im))
        else:
            test_spatial.append(np.zeros(6, dtype=np.float32))

    X_train_spatial = np.array(train_spatial, dtype=np.float32)
    X_test_spatial = np.array(test_spatial, dtype=np.float32)

    X_train_aug = np.hstack([X_train_base, X_train_spatial])
    X_test_aug = np.hstack([X_test_base, X_test_spatial])

    print(f"        Combined Feature Matrix: {X_train_aug.shape} (Base: {X_train_base.shape[1]} + Spatial: 6 = {X_train_aug.shape[1]} dims)")

    print("  [3/4] Scaling and Fitting CatBoost GPU Tuned...")
    scaler = StandardScaler()
    X_tr = scaler.fit_transform(X_train_aug)
    X_te = scaler.transform(X_test_aug)

    clf = cb.CatBoostClassifier(
        iterations=600,
        depth=6,
        learning_rate=0.05,
        l2_leaf_reg=3.0,
        auto_class_weights="Balanced",
        task_type="GPU",
        verbose=0,
        random_seed=42
    )

    t0 = time.time()
    clf.fit(X_tr, train_labels)
    t_fit = time.time() - t0

    print("  [4/4] Evaluating on Split 1 Held-Out Test Manifest...")
    y_pred = clf.predict(X_te).ravel()
    y_true = np.asarray(test_labels)

    acc = accuracy_score(y_true, y_pred)
    macro_f1 = f1_score(y_true, y_pred, average="macro")
    rep = classification_report(y_true, y_pred, target_names=CLASS_NAMES, output_dict=True)

    n_errors = int(np.sum(y_pred != y_true))
    c0_rec = rep["Speed 20"]["recall"]
    c0_prec = rep["Speed 20"]["precision"]
    c0_f1 = rep["Speed 20"]["f1-score"]

    print(f"\n{'='*80}")
    print("📊 OPTION A TEST RESULTS (SPLIT 1)")
    print(f"{'='*80}")
    print(f"  Accuracy:      {acc*100:6.2f}%  (Baseline Tuned was 98.86%)")
    print(f"  Macro-F1:      {macro_f1*100:6.2f}%  (Baseline Tuned was 98.40%)")
    print(f"  Speed 20 F1:   {c0_f1*100:6.2f}%  (Recall: {c0_rec*100:.1f}%, Precision: {c0_prec*100:.1f}%)")
    print(f"  Total Errors:  {n_errors} / 1050  (Baseline Tuned had 12 errors)")
    print(f"  Fit Time:      {t_fit:.1f}s")
    print(f"{'='*80}")

    if n_errors < 12:
        print(f"🚀 SUCCESS: Option A reduced errors from 12 to {n_errors} (+{(12-n_errors)} frames fixed!)")
    elif n_errors == 12:
        print(f"⚖️ NEUTRAL: Option A matches the baseline with exactly {n_errors} errors.")
    else:
        print(f"⚠️ REGRESSION: Option A increased errors to {n_errors}.")

    # Inspect error samples
    err_idx = np.where(y_pred != y_true)[0]
    print(f"\nRemaining {len(err_idx)} Error Samples:")
    for idx in err_idx:
        p = test_paths[idx]
        print(f"  Err {idx:4d}: {str(p):<35} | True: {CLASS_NAMES[y_true[idx]]} -> Pred: {CLASS_NAMES[y_pred[idx]]}")


if __name__ == "__main__":
    run_test()

