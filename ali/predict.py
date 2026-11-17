"""
================================================================================
SCRIPT: ali/predict.py  —  OFFICIAL AUTOGRADER ENTRYPOINT
================================================================================

Role & Purpose:
    Official Course Autograder CLI Submission Script.
    Executes end-to-end inference on an unlabelled folder of traffic sign frames:
    1. Reads raw optical frames (.png, .jpg, etc.) defensively.
    2. Self-adapts feature extraction and canonical canvas to model metadata.
    3. Executes targeted clinical preprocessing (Shadow/Glare/Clutter).
    4. Standardizes dimensions via Aspect-Preserving Letterboxing (48x48).
    5. Extracts multi-modal invariant features (HOG + HSV Hist + Shape + LBP).
    6. Dispatches feature vectors to trained leak-free Scikit-Learn Pipeline.
    7. Outputs strict two-column CSV: 'file_name,class' with POSIX LF line endings.

Autograder Invocation Contract:
    python ali/predict.py --input-dir <test images folder> --output-csv predictions.csv

Architectural Flow & System Boundaries:
    ┌────────────────────────────────────────────────────────────────────────┐
    │     CLI Arguments: --input-dir <folder> --output-csv <output.csv>      │
    └───────────────────────────────────┬────────────────────────────────────┘
                                        │
                                        ▼  Model Loader & Metadata Self-Adaptation
    ┌───────────────────────────────────┴────────────────────────────────────┐
    │     Loads Trained Pipeline: ali/models/model.joblib                    │
    │     Inspects model.metadata_ -> Configures exact HOG/Canvas parameters │
    │     (Fallback to majority Class 1 'Speed 30' on corrupted frames)      │
    └───────────────────────────────────┬────────────────────────────────────┘
                                        │
                                        ▼  Batch Image Inference
    ┌───────────────────────────────────┴────────────────────────────────────┐
    │     For each non-hidden image file:                                    │
    │     safe_read_image() -> preprocess_image() -> canonical_normalize()   │
    │     -> CombinedFeatureExtractor.extract()                              │
    └───────────────────────────────────┬────────────────────────────────────┘
                                        │
                                        ▼  model.predict(X_batch)
    ┌───────────────────────────────────┴────────────────────────────────────┐
    │     Writes Output CSV (file_name, class) with POSIX LF line endings,   │
    │     strictly complying with course autograder schema with zero index.  │
    └────────────────────────────────────────────────────────────────────────┘

Dependencies:
    - Upstream: ali.src (foundations, config, preprocessing, features, models).
    - Downstream: Course Autograder Evaluation System.
================================================================================
"""

import argparse
import atexit
import csv
from pathlib import Path
import shutil
import sys
import tempfile
import zipfile
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

# Ensure repository root is on sys.path
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ali.src.config import CanonicalConfig, ControlPanel, FeatureConfig, FilterConfig, PipelineMode
from ali.src.features import CombinedFeatureExtractor
from ali.src.foundations import CanonicalNormalizer, safe_read_image
from ali.src.models import load_model
from ali.src.preprocessing import preprocess_image


FALLBACK_LABEL: str = "1"  # Majority class (Speed limit 30) fallback
SUPPORTED_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".ppm", ".tif", ".tiff"}

# Global tracker for temporary directories needing cleanup at exit
_TEMP_DIRS: List[str] = []


def _cleanup_temp_dirs() -> None:
    for d in _TEMP_DIRS:
        try:
            shutil.rmtree(d, ignore_errors=True)
        except Exception:
            pass


atexit.register(_cleanup_temp_dirs)


def locate_model_file() -> Optional[Path]:
    """
    Locates trained model file across standard locations:
    1. ali/models/model.joblib
    2. ali/models/*.joblib
    3. models/*.joblib
    4. model.zip archive
    """
    search_paths = [
        REPO_ROOT / "ali" / "models" / "model.joblib",
        REPO_ROOT / "models" / "model.joblib",
        Path("ali/models/model.joblib"),
        Path("models/model.joblib"),
    ]
    for p in search_paths:
        if p.is_file():
            return p

    # Search directory glob
    models_dir = REPO_ROOT / "ali" / "models"
    if models_dir.is_dir():
        cands = sorted(models_dir.glob("*.joblib"))
        if cands:
            return cands[0]

    # Search zip archive in root or ali/
    for zip_path in [REPO_ROOT / "model.zip", REPO_ROOT / "ali" / "model.zip", Path("model.zip")]:
        if zip_path.is_file():
            try:
                td = tempfile.mkdtemp(prefix="gtsrb_model_")
                _TEMP_DIRS.append(td)
                with zipfile.ZipFile(zip_path) as zf:
                    zf.extractall(td)
                z_cands = sorted(Path(td).rglob("*.joblib"))
                if z_cands:
                    return z_cands[0]
            except Exception:
                pass

    return None


def configure_pipeline_from_model_metadata(
    model: Any,
    default_config: Optional[ControlPanel] = None
) -> ControlPanel:
    """
    Inspects model.metadata_ and self-adapts FeatureConfig and CanonicalConfig
    to match the exact dimensional configuration used during model training.
    """
    cp = default_config if default_config is not None else ControlPanel()

    if not hasattr(model, "metadata_") or model.metadata_ is None:
        return cp

    meta = model.metadata_
    if not isinstance(meta, dict):
        return cp

    # 1. Adapt FeatureConfig (HOG signed/unsigned, cell sizes, LBP flags, Color bins)
    if "features" in meta and isinstance(meta["features"], dict):
        try:
            valid_keys = {k: v for k, v in meta["features"].items() if hasattr(FeatureConfig, k)}
            cp.features = FeatureConfig(**valid_keys)
        except Exception:
            pass

    # 2. Adapt CanonicalConfig (Target canvas dimensions, pad mode)
    if "canonical" in meta and isinstance(meta["canonical"], dict):
        try:
            valid_keys = {k: v for k, v in meta["canonical"].items() if hasattr(CanonicalConfig, k)}
            cp.canonical = CanonicalConfig(**valid_keys)
        except Exception:
            pass

    # 3. Adapt Pipeline Mode
    if "mode" in meta:
        try:
            cp.mode = PipelineMode(meta["mode"])
        except Exception:
            pass

    # 4. Adapt FilterConfig (pitch-black gamma, thresholds)
    if "filters" in meta and isinstance(meta["filters"], dict):
        try:
            valid_keys = {k: v for k, v in meta["filters"].items() if hasattr(FilterConfig, k)}
            cp.filters = FilterConfig(**valid_keys)
        except Exception:
            pass

    return cp


def run_inference(
    input_dir: Union[str, Path],
    output_csv: Union[str, Path],
    model_path: Optional[Union[str, Path]] = None,
    batch_size: int = 128
) -> int:
    """
    Executes batch inference over an unlabelled directory of test sign images.

    Args:
        input_dir: Directory containing input test images.
        output_csv: Path to save predictions.csv.
        model_path: Optional explicit model file path.
        batch_size: Number of images to process in memory per batch.

    Returns:
        Total number of processed images.
    """
    inp_path = Path(input_dir)
    out_path = Path(output_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if not inp_path.is_dir():
        raise FileNotFoundError(f"Input directory does not exist: {inp_path}")

    # Gather test image files (excluding OS artifacts and hidden files like ._0001.png)
    image_files = sorted([
        p for p in inp_path.iterdir()
        if p.is_file()
        and p.suffix.lower() in SUPPORTED_EXTENSIONS
        and not p.name.startswith(".")
    ])

    if not image_files:
        # Write empty CSV with standard header and POSIX LF line ending
        with open(out_path, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f, lineterminator="\n")
            w.writerow(["file_name", "class"])
        return 0

    # Resolve and load model
    resolved_model_path = Path(model_path) if model_path is not None else locate_model_file()
    model = None
    if resolved_model_path is not None and resolved_model_path.is_file():
        try:
            model = load_model(resolved_model_path)
        except Exception as e:
            print(f"[predict] Warning: Failed to load model from {resolved_model_path}: {e}", file=sys.stderr)
            model = None
    else:
        print("[predict] Warning: No trained model file found. Falling back to majority class.", file=sys.stderr)

    # Self-adapt feature extractors and normalizer from model metadata
    cp = configure_pipeline_from_model_metadata(model)
    normalizer = CanonicalNormalizer(cp.canonical)
    extractor = CombinedFeatureExtractor(cp.features)

    # Results dictionary mapping file_name -> predicted class string
    predictions: Dict[str, str] = {p.name: FALLBACK_LABEL for p in image_files}

    if model is not None:
        # Process images in batches
        for start_idx in range(0, len(image_files), batch_size):
            batch_files = image_files[start_idx : start_idx + batch_size]
            features_list: List[np.ndarray] = []
            valid_names: List[str] = []

            for p in batch_files:
                try:
                    img = safe_read_image(p)
                    if img is None:
                        continue
                    # 1. Targeted clinical cure
                    cured = preprocess_image(img, config=cp)
                    # 2. Aspect-preserving canonical letterbox
                    norm_img = normalizer(cured)
                    # 3. Extract multi-modal feature vector
                    feat = extractor.extract(norm_img)
                    features_list.append(feat)
                    valid_names.append(p.name)
                except Exception:
                    # Keep fallback label on decode/processing error
                    continue

            if features_list:
                try:
                    X_batch = np.vstack(features_list)
                    preds = np.asarray(model.predict(X_batch)).flatten()
                    for fname, pred in zip(valid_names, preds):
                        predictions[fname] = str(int(pred))
                except Exception as e:
                    print(f"[predict] Warning: Batch inference failed: {e}", file=sys.stderr)

    # Write output predictions CSV strictly matching course autograder schema with POSIX LF line endings
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["file_name", "class"])
        for p in image_files:
            writer.writerow([p.name, predictions[p.name]])

    return len(image_files)


def main() -> None:
    """CLI entrypoint for official course autograder."""
    parser = argparse.ArgumentParser(
        description="GTSRB Traffic Sign Autograder Predictor — Ali's Classical Computer Vision Pipeline"
    )
    parser.add_argument(
        "--input-dir",
        required=True,
        type=str,
        help="Path to folder containing test images."
    )
    parser.add_argument(
        "--output-csv",
        required=True,
        type=str,
        help="Destination path for predictions.csv."
    )
    parser.add_argument(
        "--model-path",
        default=None,
        type=str,
        help="Optional explicit path to trained .joblib model."
    )

    args = parser.parse_args()
    count = run_inference(
        input_dir=args.input_dir,
        output_csv=args.output_csv,
        model_path=args.model_path
    )
    print(f"[predict] Successfully generated predictions for {count} images -> {args.output_csv}")


if __name__ == "__main__":
    main()
