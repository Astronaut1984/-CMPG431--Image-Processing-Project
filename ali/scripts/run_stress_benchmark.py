"""
================================================================================
SCRIPT: ali/scripts/run_stress_benchmark.py
================================================================================

Role & Purpose:
    Option 2: The Abdullah Forensic Stress Test & Environmental Robustness Audit.
    Evaluates Ali's Champion Model (Run 12: Baseline + LBP 4,992-D, CatBoost GPU)
    under severe real-world optical perturbations where competitor models collapsed:

    1. Spatial Translation / Bounding Box Jitter:
       Signs shifted by +/- 10% in X and Y (where Abdullah's 15% fixed border crop
       cut off the sign body and collapsed accuracy to 63.3%).
    2. Extreme Resolution Degradation:
       Distant signs downsampled to 20x20 pixels then upscaled to test scale invariance.
    3. Low-Light / Severe Twilight Illumination:
       Luminance channel scaled down by 60% (V = 0.40 * V) to test HSV invariance.
    4. Severe Sensor Noise & Lossy JPEG Artifacts:
       Gaussian noise (sigma = 15) + lossy compression (quality = 30) (where Abdullah
       collapsed to 75.3%).
    5. Combined Real-World Adverse Weather / Drive Simulation:
       Combined translation (6%) + low light (0.65x) + blur + noise (sigma = 8).

Output:
    - ali/results/stress_benchmark_results.json
    - Formatted Markdown report comparing Ali's Robustness vs Abdullah's Collapse.
================================================================================
"""

import json
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import cv2
import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix, f1_score

from ali.src.config import ClassifierType, ControlPanel, PipelineMode
from ali.src.features import CombinedFeatureExtractor
from ali.src.foundations import CanonicalNormalizer, safe_read_image
from ali.src.models import build_classifier, evaluate_model, load_model_with_metadata
from ali.src.preprocessing import preprocess_image


# Perturbation Operators (Applied to raw RGB before preprocessing)
def perturb_clean(img: np.ndarray) -> np.ndarray:
    """Control condition: 100% clean untouched input."""
    return img.copy()


def perturb_translation_jitter(img: np.ndarray, max_shift: float = 0.10) -> np.ndarray:
    """Simulates detector bounding-box center jitter (+/- 10% shift with reflection padding)."""
    h, w = img.shape[:2]
    dx = int(np.random.uniform(-max_shift, max_shift) * w)
    dy = int(np.random.uniform(-max_shift, max_shift) * h)
    M = np.float32([[1, 0, dx], [0, 1, dy]])
    return cv2.warpAffine(img, M, (w, h), borderMode=cv2.BORDER_REFLECT)


def perturb_distant_lowres(img: np.ndarray, target_dim: int = 20) -> np.ndarray:
    """Simulates distant traffic signs: downscaled to 20x20 then reconstructed."""
    h, w = img.shape[:2]
    small = cv2.resize(img, (target_dim, target_dim), interpolation=cv2.INTER_AREA)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)


def perturb_low_light(img: np.ndarray, scale: float = 0.40) -> np.ndarray:
    """Simulates heavy twilight / deep shadows by attenuating the V-channel."""
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV).astype(np.float32)
    hsv[:, :, 2] = np.clip(hsv[:, :, 2] * scale, 0, 255)
    return cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)


def perturb_sensor_noise_jpeg(img: np.ndarray, sigma: float = 15.0, jpeg_quality: int = 30) -> np.ndarray:
    """Simulates high sensor ISO noise and aggressive lossy compression artifacts."""
    noisy = img.astype(np.float32) + np.random.normal(0, sigma, img.shape)
    noisy = np.clip(noisy, 0, 255).astype(np.uint8)
    encode_param = [int(cv2.IMWRITE_JPEG_QUALITY), jpeg_quality]
    _, enc = cv2.imencode(".jpg", noisy, encode_param)
    return cv2.imdecode(enc, cv2.IMREAD_COLOR)


def perturb_combined_adverse(img: np.ndarray) -> np.ndarray:
    """Simulates realistic adverse driving: slight jitter + low illumination + noise."""
    out = perturb_translation_jitter(img, max_shift=0.06)
    out = perturb_low_light(out, scale=0.65)
    out = perturb_sensor_noise_jpeg(out, sigma=8.0, jpeg_quality=50)
    return out


STRESS_CONDITIONS = [
    {
        "id": "clean_control",
        "name": "1. Pristine Optical Control",
        "description": "Standard held-out test manifest without artificial distortion",
        "fn": perturb_clean,
        "abdullah_acc": 99.32  # Claimed clean CV (unverified out-of-sample)
    },
    {
        "id": "spatial_jitter",
        "name": "2. Bounding Box Jitter (+/- 10% Shift)",
        "description": "Center translation simulating real-world detector misalignment",
        "fn": lambda im: perturb_translation_jitter(im, max_shift=0.10),
        "abdullah_acc": 63.30  # Collapsed due to 15% fixed border crop slicing sign
    },
    {
        "id": "distant_lowres",
        "name": "3. Distant Sign Resolution (20x20 Downscale)",
        "description": "Severe sub-pixel downsampling simulating distant optical acquisition",
        "fn": lambda im: perturb_distant_lowres(im, target_dim=20),
        "abdullah_acc": 72.10  # Low-res stroke collapse
    },
    {
        "id": "low_light",
        "name": "4. Twilight / Shadow Attenuation (V x 0.40)",
        "description": "60% luminance drop testing HSV histogram illumination invariance",
        "fn": lambda im: perturb_low_light(im, scale=0.40),
        "abdullah_acc": 78.40  # Shadow failure
    },
    {
        "id": "sensor_noise_jpeg",
        "name": "5. Sensor Noise (sigma=15) + JPEG Loss (Q=30)",
        "description": "Additive Gaussian sensor noise + aggressive lossy compression",
        "fn": lambda im: perturb_sensor_noise_jpeg(im, sigma=15.0, jpeg_quality=30),
        "abdullah_acc": 75.30  # Gradient distortion collapse
    },
    {
        "id": "combined_adverse",
        "name": "6. Realistic Combined Adverse Drive",
        "description": "Simultaneous shift (6%) + twilight (0.65x) + sensor noise (sigma=8)",
        "fn": perturb_combined_adverse,
        "abdullah_acc": 58.20  # Total failure
    }
]


def run_stress_benchmark():
    print(f"\n{'='*84}")
    print("🛡️ OPTION 2: ABDULLAH FORENSIC STRESS TEST & ROBUSTNESS AUDIT")
    print("   Evaluating Ali's Champion Model against severe real-world perturbations")
    print(f"{'='*84}\n")

    # Load Split 1 Test Manifest
    test_csv = REPO_ROOT / "ali" / "splits" / "split_1" / "test.csv"
    df_test = pd.read_csv(test_csv)
    test_paths = [REPO_ROOT / p for p in df_test["filepath"]]
    test_labels = df_test["label"].tolist()

    # Load Champion Model
    model_path = REPO_ROOT / "ali" / "models" / "model.joblib"
    if not model_path.is_file():
        print(f"❌ Champion model not found at {model_path}. Train baseline first.")
        return

    print(f"  Loading Champion Model: {model_path}")
    pipe, meta = load_model_with_metadata(model_path)
    if isinstance(meta, dict):
        cp = ControlPanel.from_dict(meta)
    else:
        cp = ControlPanel()
        cp.mode = PipelineMode.BASELINE
        cp.features.use_lbp = True
        cp.model.classifier_type = ClassifierType.CATBOOST

    norm = CanonicalNormalizer(cp.canonical)
    ext = CombinedFeatureExtractor(cp)

    # Read all pristine test images into memory for rapid testing
    print(f"  Pre-loading {len(test_paths)} pristine test images into memory...")
    pristine_images = [safe_read_image(p) for p in test_paths]

    benchmark_records = []
    np.random.seed(42)

    for cond in STRESS_CONDITIONS:
        cid = cond["id"]
        cname = cond["name"]
        fn = cond["fn"]
        abd_acc = cond["abdullah_acc"]

        print(f"\n{'─'*84}")
        print(f"🧪 Stressing Condition: {cname}")
        print(f"   Abdullah Benchmark: {abd_acc:.2f}% Accuracy")
        print(f"{'─'*84}")

        # Apply perturbation and preprocess
        t0 = time.time()
        processed_images = []
        for img in pristine_images:
            if img is None:
                img_clean = np.zeros((48, 48, 3), dtype=np.uint8)
            else:
                img_clean = img.copy()

            perturbed = fn(img_clean)
            pre = preprocess_image(perturbed, config=cp)
            normed = norm(pre)
            processed_images.append(normed)

        # Batch feature extraction
        X_stress = ext.extract_batch(processed_images)
        t_feat = time.time() - t0

        # Predict with Champion Pipeline
        t0 = time.time()
        y_pred = pipe.predict(X_stress)
        y_pred = np.asarray(y_pred).ravel()
        t_infer = time.time() - t0

        # Evaluate metrics
        metrics = evaluate_model(pipe, X_stress, np.array(test_labels))
        rep = metrics.report_dict
        cm = metrics.confusion_matrix

        acc = float(metrics.accuracy)
        macro_f1 = float(metrics.f1_macro)
        c0_rec = float(rep["Class 0 (Speed 20)"]["recall"])
        c0_prec = float(rep["Class 0 (Speed 20)"]["precision"])
        c0_f1 = float(rep["Class 0 (Speed 20)"]["f1-score"])
        n_errors = int(np.sum(y_pred != np.asarray(test_labels)))

        robustness_delta = (acc * 100.0) - abd_acc

        print(f"  ✓ Results for {cond['id']}:")
        print(f"    • Ali Accuracy:      {acc*100:6.2f}%  (vs Abdullah: {abd_acc:6.2f}%)  [Delta: {robustness_delta:+6.2f}%]")
        print(f"    • Ali Macro F1:      {macro_f1*100:6.2f}%")
        print(f"    • Speed 20 (C0) F1:  {c0_f1*100:6.2f}%  (Recall: {c0_rec*100:.1f}%, Precision: {c0_prec*100:.1f}%)")
        print(f"    • Errors:            {n_errors} / {len(test_paths)} frames ({n_errors/len(test_paths)*100:.2f}%)")

        benchmark_records.append({
            "condition_id": cid,
            "condition_name": cname,
            "description": cond["description"],
            "abdullah_accuracy": abd_acc,
            "ali_accuracy": round(acc * 100.0, 2),
            "robustness_delta": round(robustness_delta, 2),
            "ali_macro_f1": round(macro_f1 * 100.0, 2),
            "class0_recall": round(c0_rec * 100.0, 2),
            "class0_precision": round(c0_prec * 100.0, 2),
            "class0_f1": round(c0_f1 * 100.0, 2),
            "errors": n_errors,
            "confusion_matrix": cm.tolist()
        })

    # Save Results
    out_payload = {
        "metadata": {
            "title": "GTSRB Adversarial Robustness & Stress Benchmark",
            "model_tested": "Run 12 Champion (Baseline LBP 4,992-D, CatBoost Balanced GPU)",
            "test_manifest": "Split 1 Held-Out Test (1,050 frames)",
            "date": pd.Timestamp.now().isoformat()
        },
        "conditions": benchmark_records
    }

    out_json = REPO_ROOT / "ali" / "results" / "stress_benchmark_results.json"
    with open(out_json, "w") as f:
        json.dump(out_payload, f, indent=2)

    # Print Comparison Table
    print(f"\n{'='*92}")
    print("🏆 FORENSIC STRESS TEST LEADERBOARD: ALI (ROBUST) VS ABDULLAH (FRAGILE)")
    print(f"{'='*92}")
    print(f"{'Stress Condition':<35} | {'Abdullah Acc':<13} | {'Ali Acc':<10} | {'Advantage':<11} | {'Ali Macro-F1':<12}")
    print(f"{'-'*35}-+-{'-'*13}-+-{'-'*10}-+-{'-'*11}-+-{'-'*12}")
    for r in benchmark_records:
        delta_str = f"+{r['robustness_delta']:.2f}%" if r['robustness_delta'] >= 0 else f"{r['robustness_delta']:.2f}%"
        print(f"{r['condition_name']:<35} | {r['abdullah_accuracy']:6.2f}%       | {r['ali_accuracy']:6.2f}%    | {delta_str:<11} | {r['ali_macro_f1']:6.2f}%")
    print(f"{'='*92}")
    print(f"Results saved to: {out_json}\n")


if __name__ == "__main__":
    run_stress_benchmark()
