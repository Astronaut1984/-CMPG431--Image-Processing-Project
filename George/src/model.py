"""Everything that LEARNS from data lives in this Pipeline, so cross-validation
refits it per fold and nothing leaks from the validation part."""

from sklearn.decomposition import PCA
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from .config import SEED


def build_pipeline() -> Pipeline:
    return Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "pca",
                PCA(n_components=0.95, random_state=SEED),
            ),  # optional, remove if unused
            (
                "clf",
                SVC(
                    kernel="rbf",
                    C=10,
                    gamma="scale",
                    class_weight="balanced",
                    random_state=SEED,
                ),
            ),
        ]
    )
    # Swap "clf" for RandomForest / CatBoost etc. to compare. Keep seeds fixed
    # (predict.py must be deterministic) and thread counts CPU-friendly.
