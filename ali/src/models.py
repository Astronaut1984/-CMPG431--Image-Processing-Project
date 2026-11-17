"""
================================================================================
MODULE: ali.src.models
================================================================================

Role & Purpose:
    Scikit-Learn Model Factory, Feature Scaler Pipelines & Ensemble Builders.
    Integrates feature scaling, optional dimensionality reduction, and calibrated
    classifiers into unified, leak-free Scikit-Learn Pipelines.

Architectural Flow & System Boundaries:
    ┌────────────────────────────────────────────────────────────────────────┐
    │                 Dense 1D Feature Matrix (N x D float32)                │
    └───────────────────────────────────┬────────────────────────────────────┘
                                        │
                                        ▼
    ┌────────────────────────────────────────────────────────────────────────┐
    │             Stage 1: StandardScaler() [Fitted strictly on Train]       │
    │             z = (x - mu_train) / (sigma_train + eps)                   │
    └───────────────────────────────────┬────────────────────────────────────┘
                                        │
                                        ▼  Optional: if config.model.use_pca
    ┌────────────────────────────────────────────────────────────────────────┐
    │             Stage 2 (Optional): PCA(n_components=0.95)                 │
    └───────────────────────────────────┬────────────────────────────────────┘
                                        │
                                        ▼
    ┌────────────────────────────────────────────────────────────────────────┐
    │             Stage 3: Classifier Dispatcher                             │
    │   ├── LinearSVC(C=0.1, dual=False, class_weight='balanced')            │
    │   ├── SVC(kernel='rbf', probability=True, C=5.0)                       │
    │   ├── RandomForestClassifier(n_estimators=200, n_jobs=-1)             │
    │   ├── KNeighborsClassifier(n_neighbors=5, weights='distance')         │
    │   └── VotingClassifier(Soft Voting: 75% Linear SVM / 25% RF)          │
    └───────────────────────────────────┬────────────────────────────────────┘
                                        │
                                        ▼
    ┌────────────────────────────────────────────────────────────────────────┐
    │   Unified Output: Predictions y_pred in {0, 1, 2, 3, 4}                │
    │   Class-Balanced Evaluation Metrics (Accuracy, Macro-F1, Confusion)    │
    └────────────────────────────────────────────────────────────────────────┘

Provenance & Theoretical Calibration:
    1. StandardScaler encapsulation inside Pipeline:
       Fitting scaler parameters (mu, sigma) strictly on X_train guarantees zero
       information leakage into validation or test folds.
    2. Class Balancing ('balanced'):
       Assigns inverse-frequency weights w_c = N / (K * N_c) during optimization,
       ensuring minority Class 0 (only 210 frames) receives 8.1x penalty weight.
    3. Primal SVM Solver (dual=False):
       In high-dimensional feature spaces where N_samples >= N_features (N ~ 5,000,
       D ~ 4,048), primal optimization converges faster and eliminates Liblinear
       numerical oscillation warnings.
    4. Asymmetric Soft Voting (0.75 SVM, 0.25 RF):
       Combines the high-margin decision boundary of calibrated SVM with the non-linear
       random subspace exploration of Random Forest.
    5. Clean Process Parallelism:
       VotingClassifier runs sequentially across its 2 estimators (n_jobs=None)
       allowing RandomForestClassifier to cleanly utilize 100% of CPU cores without
       nested joblib process contention or memory duplication.

Dependencies:
    - Upstream: ali.src.config (ModelConfig, ClassifierType, ControlPanel).
    - Downstream: ali.src.tuning, ali.src.tracker, ali.predict, notebooks.
================================================================================
"""

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import joblib
import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC, SVC

from ali.src.config import ClassifierType, ControlPanel, ModelConfig

_CUDA_AVAILABLE: Optional[bool] = None


def _is_cuda_available() -> bool:
    """Detects whether NVIDIA CUDA acceleration is functional for XGBoost/CatBoost."""
    global _CUDA_AVAILABLE
    if _CUDA_AVAILABLE is not None:
        return _CUDA_AVAILABLE
    try:
        import xgboost as xgb
        clf = xgb.XGBClassifier(tree_method="hist", device="cuda", n_estimators=1)
        clf.fit(np.zeros((2, 2)), np.array([0, 1]))
        _CUDA_AVAILABLE = True
    except Exception:
        _CUDA_AVAILABLE = False
    return _CUDA_AVAILABLE


# ==============================================================================
# 1. EVALUATION METRICS DATACLASS
# ==============================================================================

@dataclass
class EvaluationMetrics:
    """
    Standardized Telemetry Package for Model Evaluation.

    Attributes:
        accuracy: Overall classification accuracy in [0.0, 1.0].
        f1_macro: Unweighted mean of per-class F1 scores (primary course metric).
        f1_weighted: Sample-weighted mean of per-class F1 scores.
        per_class_f1: Dictionary mapping integer class label to F1 score (all 5 classes guaranteed).
        confusion_matrix: 5x5 integer confusion matrix.
        confusion_matrix_normalized: 5x5 float confusion matrix normalized by ground truth rows (recall).
        report_dict: Detailed scikit-learn classification report as a dictionary.
        report_text: Human-readable classification report string.
        predictions: 1D array of predicted class labels.
        probabilities: Optional 2D array of class probabilities (N, 5).
    """
    accuracy: float
    f1_macro: float
    f1_weighted: float
    per_class_f1: Dict[int, float]
    confusion_matrix: np.ndarray
    confusion_matrix_normalized: np.ndarray
    report_dict: Dict[str, Any]
    report_text: str
    predictions: np.ndarray
    probabilities: Optional[np.ndarray] = None

    def to_dict(self) -> Dict[str, Any]:
        """Converts scalar metrics to a dictionary for experiment logging."""
        return {
            "accuracy": float(self.accuracy),
            "f1_macro": float(self.f1_macro),
            "f1_weighted": float(self.f1_weighted),
            "per_class_f1": {int(k): float(v) for k, v in self.per_class_f1.items()},
            "confusion_matrix": self.confusion_matrix.tolist(),
            "confusion_matrix_normalized": self.confusion_matrix_normalized.tolist(),
        }


# ==============================================================================
# 2. MODEL FACTORY BUILDER
# ==============================================================================

def build_classifier(
    config: Optional[Union[ModelConfig, ControlPanel, Any]] = None,
    classifier_type: Optional[Union[str, ClassifierType]] = None,
    use_scaler: bool = True
) -> Pipeline:
    """
    Builds a Scikit-Learn Pipeline encapsulating StandardScaler and the classifier.

    Role & Rationale:
        Encapsulating the scaler inside Pipeline ensures that during cross-validation
        and testing, feature standardization parameters (mu, sigma) are computed
        strictly on training folds and applied zero-leakage to validation/test sets.

    Mathematical Formulation:
        1. StandardScaler:
           z = (x - mu_train) / (sigma_train + 1e-7)

        2. Linear SVM (dual=False):
           min_{w, b} 0.5 * ||w||_2^2 + C * sum_i w_{y_i} * max(0, 1 - y_i * (w^T z_i + b))^2
           where w_{y_i} is the balanced class weight: N_total / (5 * N_{y_i}).

        3. Asymmetric Soft Voting:
           P(y=c | z) = alpha_svm * P_svm(y=c | z) + alpha_rf * P_rf(y=c | z)
           with default calibrated weights alpha_svm = 0.75, alpha_rf = 0.25.

    Args:
        config: Optional ModelConfig or ControlPanel. If None, default ModelConfig() is used.
        classifier_type: Optional explicit override for classifier_type.
        use_scaler: If True (default), prepends StandardScaler() as the first pipeline step.

    Returns:
        Pipeline ready for .fit(X, y) and .predict(X).
    """
    # Resolve ModelConfig
    if config is None:
        cfg = ModelConfig()
    elif hasattr(config, "model"):
        cfg = config.model
    elif isinstance(config, ModelConfig):
        cfg = config
    else:
        cfg = ModelConfig()

    # Resolve classifier type
    if classifier_type is not None:
        c_type = ClassifierType(classifier_type) if isinstance(classifier_type, str) else classifier_type
    else:
        c_type = cfg.classifier_type

    # Construct Pipeline steps list
    steps: List[Tuple[str, Any]] = []

    # Step 1: Feature Standardization (Zero-Leakage Scaler)
    if use_scaler:
        steps.append(("scaler", StandardScaler()))

    # Step 2: Optional PCA Dimensionality Reduction
    if cfg.use_pca:
        steps.append((
            "pca",
            PCA(n_components=cfg.pca_n_components, random_state=cfg.random_state)
        ))

    # Step 3: Instantiate Selected Classifier
    if c_type == ClassifierType.LINEAR_SVM:
        clf = LinearSVC(
            C=cfg.svm_c,
            dual=cfg.svm_dual,
            class_weight=cfg.class_weight,
            max_iter=cfg.svm_max_iter,
            random_state=cfg.random_state
        )

    elif c_type == ClassifierType.RBF_SVM:
        base_svc = SVC(
            C=cfg.rbf_c,
            kernel="rbf",
            gamma=cfg.rbf_gamma,
            class_weight=cfg.class_weight,
            random_state=cfg.random_state
        )
        # In scikit-learn 1.9+, CalibratedClassifierCV is preferred over SVC(probability=True)
        clf = CalibratedClassifierCV(estimator=base_svc, ensemble=False)

    elif c_type == ClassifierType.RANDOM_FOREST:
        clf = RandomForestClassifier(
            n_estimators=cfg.rf_n_estimators,
            max_depth=cfg.rf_max_depth,
            class_weight=cfg.class_weight,
            n_jobs=cfg.n_jobs,
            random_state=cfg.random_state
        )

    elif c_type == ClassifierType.KNN:
        clf = KNeighborsClassifier(
            n_neighbors=5,
            weights="distance",
            n_jobs=cfg.n_jobs
        )

    elif c_type == ClassifierType.VOTING_ENSEMBLE:
        # Linear SVM calibrated for soft probability estimation via Platt scaling
        base_svm = LinearSVC(
            C=cfg.svm_c,
            dual=cfg.svm_dual,
            class_weight=cfg.class_weight,
            max_iter=cfg.svm_max_iter,
            random_state=cfg.random_state
        )
        calibrated_svm = CalibratedClassifierCV(estimator=base_svm, cv=3)

        base_rf = RandomForestClassifier(
            n_estimators=cfg.rf_n_estimators,
            max_depth=cfg.rf_max_depth,
            class_weight=cfg.class_weight,
            n_jobs=cfg.n_jobs,
            random_state=cfg.random_state
        )

        weights_list = list(cfg.voting_weights) if hasattr(cfg, "voting_weights") else [0.75, 0.25]
        # VotingClassifier uses n_jobs=None to avoid nested multiprocessing thrashing
        # while base_rf fully utilizes multi-core parallelism via its own n_jobs=-1
        clf = VotingClassifier(
            estimators=[("calibrated_svm", calibrated_svm), ("rf", base_rf)],
            voting="soft",
            weights=weights_list,
            n_jobs=None
        )

    elif c_type == ClassifierType.XGBOOST:
        import xgboost as xgb
        device = "cuda" if _is_cuda_available() else "cpu"
        clf = xgb.XGBClassifier(
            n_estimators=400,
            max_depth=6,
            learning_rate=0.06,
            subsample=0.85,
            colsample_bytree=0.85,
            tree_method="hist",
            device=device,
            random_state=cfg.random_state
        )

    elif c_type == ClassifierType.CATBOOST:
        import catboost as cb
        cb_task = "GPU" if _is_cuda_available() else "CPU"
        clf = cb.CatBoostClassifier(
            iterations=getattr(cfg, "cb_iterations", 600),
            depth=getattr(cfg, "cb_depth", 6),
            learning_rate=getattr(cfg, "cb_learning_rate", 0.05),
            l2_leaf_reg=getattr(cfg, "cb_l2_leaf_reg", 3.0),
            task_type=cb_task,
            random_seed=cfg.random_state,
            auto_class_weights="Balanced",
            verbose=0
        )

    elif c_type == ClassifierType.GPU_ENSEMBLE:
        # Tri-Model Soft Voting: 50% XGBoost (GPU), 30% Calibrated Linear SVM, 20% CatBoost (GPU)
        base_svm = LinearSVC(
            C=cfg.svm_c,
            dual=cfg.svm_dual,
            class_weight=cfg.class_weight,
            max_iter=cfg.svm_max_iter,
            random_state=cfg.random_state
        )
        calibrated_svm = CalibratedClassifierCV(estimator=base_svm, cv=3)

        import xgboost as xgb
        device = "cuda" if _is_cuda_available() else "cpu"
        base_xgb = xgb.XGBClassifier(
            n_estimators=400,
            max_depth=6,
            learning_rate=0.06,
            subsample=0.85,
            colsample_bytree=0.85,
            tree_method="hist",
            device=device,
            random_state=cfg.random_state
        )

        import catboost as cb
        cb_task = "GPU" if _is_cuda_available() else "CPU"
        base_cb = cb.CatBoostClassifier(
            iterations=350,
            depth=6,
            learning_rate=0.07,
            task_type=cb_task,
            random_seed=cfg.random_state,
            auto_class_weights="Balanced",
            verbose=0
        )

        clf = VotingClassifier(
            estimators=[
                ("xgb", base_xgb),
                ("svm", calibrated_svm),
                ("cb", base_cb)
            ],
            voting="soft",
            weights=[0.50, 0.30, 0.20],
            n_jobs=None
        )

    else:
        raise ValueError(f"Unknown classifier_type: {c_type}. Supported: {[e.value for e in ClassifierType]}")

    steps.append(("classifier", clf))
    return Pipeline(steps=steps)


# ==============================================================================
# 3. EVALUATION AND METRICS ENGINE
# ==============================================================================

def evaluate_model(
    model: Pipeline,
    X: np.ndarray,
    y_true: np.ndarray,
    target_names: Optional[Sequence[str]] = None
) -> EvaluationMetrics:
    """
    Evaluates a trained classifier pipeline against test / validation data.

    Role & Rationale:
        Computes course-standard classification metrics, prioritizing Macro-F1
        to expose any performance degradation on minority classes (e.g. Class 0).

    Mathematical Formulation:
        Accuracy = (1 / N) * sum_i [y_pred_i == y_true_i]
        F1_c = 2 * (P_c * R_c) / (P_c + R_c + 1e-7)
        Macro_F1 = (1 / K) * sum_{c=0}^{K-1} F1_c
        CM_norm[i, j] = CM[i, j] / (sum_k CM[i, k] + eps)

    Args:
        model: Trained Scikit-Learn Pipeline.
        X: Feature matrix of shape (N, D).
        y_true: Ground truth 1D integer labels of shape (N,).
        target_names: Optional class name labels (defaults to GTSRB Class 0-4 names).

    Returns:
        EvaluationMetrics dataclass containing all computed scores.
    """
    if X is None or len(X) == 0:
        raise ValueError("evaluate_model received empty feature matrix X.")
    if y_true is None or len(y_true) == 0:
        raise ValueError("evaluate_model received empty labels y_true.")
    if len(X) != len(y_true):
        raise ValueError(f"Shape mismatch: X has {len(X)} rows vs y_true has {len(y_true)} rows.")

    default_names = [
        "Class 0 (Speed 20)",
        "Class 1 (Speed 30)",
        "Class 2 (No Heavy Trucks)",
        "Class 3 (Warning Triangle)",
        "Class 4 (Ahead Only)",
    ]
    if target_names is None or len(target_names) != 5:
        target_names = default_names

    # Generate predictions
    y_pred = model.predict(X)

    # Generate probabilities if supported
    y_prob = None
    if hasattr(model, "predict_proba"):
        try:
            y_prob = model.predict_proba(X)
        except Exception:
            y_prob = None

    # Compute scalar metrics
    acc = float(accuracy_score(y_true, y_pred))
    macro_f1 = float(f1_score(y_true, y_pred, labels=[0, 1, 2, 3, 4], average="macro", zero_division=0))
    weighted_f1 = float(f1_score(y_true, y_pred, labels=[0, 1, 2, 3, 4], average="weighted", zero_division=0))

    # Per-class F1 scores strictly across all 5 canonical classes
    per_class_scores = f1_score(y_true, y_pred, labels=[0, 1, 2, 3, 4], average=None, zero_division=0)
    per_class_f1: Dict[int, float] = {int(c): float(per_class_scores[c]) for c in range(5)}

    # Confusion Matrix (raw integer counts)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1, 2, 3, 4])

    # Row-normalized Confusion Matrix (per-class recall percentages)
    row_sums = cm.sum(axis=1, keepdims=True)
    cm_norm = np.zeros_like(cm, dtype=np.float64)
    np.divide(cm.astype(np.float64), row_sums, out=cm_norm, where=(row_sums > 0))

    # Detailed Classification Reports
    rep_dict = classification_report(
        y_true, y_pred,
        labels=[0, 1, 2, 3, 4],
        target_names=target_names,
        output_dict=True,
        zero_division=0
    )
    rep_text = classification_report(
        y_true, y_pred,
        labels=[0, 1, 2, 3, 4],
        target_names=target_names,
        output_dict=False,
        zero_division=0
    )

    return EvaluationMetrics(
        accuracy=acc,
        f1_macro=macro_f1,
        f1_weighted=weighted_f1,
        per_class_f1=per_class_f1,
        confusion_matrix=cm,
        confusion_matrix_normalized=cm_norm,
        report_dict=rep_dict,
        report_text=rep_text,
        predictions=y_pred,
        probabilities=y_prob
    )


# ==============================================================================
# 4. MODEL PERSISTENCE & SERIALIZATION
# ==============================================================================

def save_model(
    model: Pipeline,
    path: Union[str, Path],
    config: Optional[Any] = None,
    compress: int = 3,
    metadata: Optional[Any] = None
) -> Path:
    """
    Serializes a trained Pipeline to disk using joblib.

    Args:
        model: Trained Scikit-Learn Pipeline.
        path: Destination file path (e.g. 'ali/models/linear_svm.joblib').
        config: Optional configuration dictionary or object to bundle as metadata.
        compress: Compression level (0-9, default: 3 for fast zlib compression).
        metadata: Alias for config to bundle as metadata.

    Returns:
        Path of the saved file.
    """
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)

    meta_obj = metadata if metadata is not None else config
    payload = {
        "pipeline": model,
        "config": asdict(meta_obj) if (meta_obj is not None and hasattr(meta_obj, "__dataclass_fields__")) else meta_obj
    }

    joblib.dump(payload, dest, compress=compress)
    return dest


def load_model(path: Union[str, Path]) -> Pipeline:
    """
    Deserializes a saved classifier Pipeline from disk with validation.
    Attaches loaded metadata to pipeline.metadata_ if present.

    Args:
        path: Path to the .joblib archive.

    Returns:
        Instantiated Pipeline ready for inference.

    Raises:
        FileNotFoundError: If path does not exist.
        TypeError: If loaded object is not a Scikit-Learn Pipeline.
    """
    pipeline, _ = load_model_with_metadata(path)
    return pipeline


def load_model_with_metadata(path: Union[str, Path]) -> Tuple[Pipeline, Optional[Dict[str, Any]]]:
    """
    Deserializes a saved classifier Pipeline and associated config metadata.

    Args:
        path: Path to the .joblib archive.

    Returns:
        Tuple of (Pipeline, Optional[Dict metadata]).

    Raises:
        FileNotFoundError: If path does not exist.
        TypeError: If loaded object is not a Scikit-Learn Pipeline.
    """
    src = Path(path)
    if not src.exists():
        raise FileNotFoundError(f"Model file not found at: {src}")

    loaded = joblib.load(src)

    if isinstance(loaded, dict) and "pipeline" in loaded:
        pipeline = loaded["pipeline"]
        metadata = loaded.get("config", None)
    else:
        pipeline = loaded
        metadata = None

    if not isinstance(pipeline, Pipeline):
        raise TypeError(f"Expected a Scikit-Learn Pipeline object, but loaded {type(pipeline)} from {src}")

    # Attach metadata dynamically to pipeline object for direct access
    try:
        pipeline.metadata_ = metadata
    except Exception:
        pass

    return pipeline, metadata
