"""
================================================================================
SCRIPT: ali/scripts/train_baseline.py
================================================================================

Role & Purpose:
    Trains the baseline Linear SVM pipeline on GTSRB Split 1 training data
    and persists the serialized model to ali/models/model.joblib for autograding.
================================================================================
"""

from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import pandas as pd
from ali.src.config import ControlPanel, ClassifierType, ModelConfig
from ali.src.features import CombinedFeatureExtractor, extract_all_cached
from ali.src.foundations import CanonicalNormalizer
from ali.src.models import build_classifier, save_model, evaluate_model
from ali.src.preprocessing import preprocess_image


def main():
    split_csv = REPO_ROOT / "ali" / "splits" / "split_1" / "fold_1_train.csv"
    val_csv = REPO_ROOT / "ali" / "splits" / "split_1" / "fold_1_val.csv"

    if not split_csv.is_file():
        print(f"Split CSV not found: {split_csv}")
        return

    print(f"[train] Loading manifest: {split_csv}")
    df_train = pd.read_csv(split_csv)
    file_paths = [REPO_ROOT / p for p in df_train["filepath"]]
    labels = df_train["label"].tolist()

    cp = ControlPanel()
    # Light feature configuration for fast training during verification
    cp.features.use_lbp = False
    normalizer = CanonicalNormalizer(cp.canonical)
    extractor = CombinedFeatureExtractor(cp.features)

    print(f"[train] Extracting features for {len(file_paths)} images...")
    X_train, y_train = extract_all_cached(
        file_paths=file_paths,
        extractor=extractor,
        config=cp,
        labels=labels,
        preprocessor=preprocess_image,
        normalizer=normalizer,
        cache_dir=REPO_ROOT / "ali" / ".cache" / "features"
    )

    print(f"[train] Feature matrix shape: {X_train.shape}")
    pipe = build_classifier(cp)
    print(f"[train] Fitting pipeline: {cp.model.classifier_type.value}...")
    pipe.fit(X_train, y_train)

    # Evaluate on training set
    metrics = evaluate_model(pipe, X_train[:500], y_train[:500])
    print(f"[train] Train sample Accuracy: {metrics.accuracy*100:.2f}%, Macro-F1: {metrics.f1_macro*100:.2f}%")

    out_model = REPO_ROOT / "ali" / "models" / "model.joblib"
    save_model(pipe, out_model, config=cp)
    print(f"[train] Successfully saved model to {out_model}")


if __name__ == "__main__":
    main()

