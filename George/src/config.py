"""Central configuration. Import from here; never hard-code paths or seeds elsewhere."""

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
GEORGE = Path(__file__).resolve().parent.parent

TRAIN_DIR = ROOT / "Training_Set"
MODEL_DIR = GEORGE / "model"
MODEL_PATH = MODEL_DIR / "model.joblib"
CACHE_DIR = GEORGE / ".cache"  # add to .gitignore
RESULTS_DIR = GEORGE / "results"

SEED = 42
N_SPLITS = 5
IMG_SIZE = (64, 64)  # TODO: decide after EDA

CLASS_NAMES = {
    0: "Speed Limit 20",
    1: "Speed Limit 30",
    2: "No Heavy Trucks",
    3: "Priority at Intersection",
    4: "Go Straight",
}

# --- train / holdout split -------------------------------------------------
SPLIT_CSV = GEORGE / "split.csv"  # committed; created once by src.make_split
HOLDOUT_FRAC = 0.15
HOLDOUT_DIR = CACHE_DIR / "holdout_images"  # flat folder rebuilt by src.eval_holdout