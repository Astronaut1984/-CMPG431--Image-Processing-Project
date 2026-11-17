"""
================================================================================
MODULE: ali.src.tuning
================================================================================

Role & Purpose:
    Hyperparameter Tuning & Grid Search Engine for GTSRB Classifiers.
    Executes systematic, leak-free parameter searches strictly on validation folds
    or stratified cross-validation splits without touching test sets.
    Enforces Macro-F1 optimization to defend minority Class 0 (Speed 20).

Architectural Flow & System Boundaries:
    ┌────────────────────────────────────────────────────────────────────────┐
    │          Feature Matrices: X_train (N_tr x D), X_val (N_val x D)       │
    │          Labels:           y_train (N_tr,),   y_val (N_val,)           │
    └───────────────────────────────────┬────────────────────────────────────┘
                                        │
                                        ▼  Auto Parameter Path Normalizer
    ┌───────────────────────────────────┴────────────────────────────────────┐
    │     Inspects Pipeline: classifier__C <-> classifier__estimator__C      │
    │     Clamps inner classifier n_jobs=1 to prevent nested concurrency     │
    └───────────────────────────────────┬────────────────────────────────────┘
                                        │
                                        ▼  PredefinedSplit (Train vs Val)
    ┌───────────────────────────────────┴────────────────────────────────────┐
    │     PredefinedSplit (Train vs Val) or StratifiedKFold (Inner Folds)    │
    │     [StandardScaler fitted strictly on training folds inside Pipeline] │
    └───────────────────────────────────┬────────────────────────────────────┘
                                        │
                                        ▼  make_scorer(f1_score, average='macro')
    ┌───────────────────────────────────┴────────────────────────────────────┐
    │     GridSearchCV / RandomizedSearchCV Execution                        │
    │     - Linear SVM: C in [0.01, 0.05, 0.1, 0.5, 1.0, 5.0]                │
    │     - RBF SVM:    C in [1, 5, 10], gamma in ['scale', 0.01, 0.001]     │
    │     - RF:         n_estimators in [100, 200], max_depth in [15, 20]    │
    │     - Voting:     weights in [[0.75, 0.25], [0.8, 0.2], [0.7, 0.3]]    │
    └───────────────────────────────────┬────────────────────────────────────┘
                                        │
                                        ▼
    ┌────────────────────────────────────────────────────────────────────────┐
    │     TuningResult:                                                      │
    │     - best_params: Stripped & Pipeline-prefixed parameters             │
    │     - best_score:  Peak Macro-F1 validation score                      │
    │     - best_estimator: Fitted strictly on X_train (Zero Contamination)  │
    │     - best_estimator_full: Refitted on X_train + X_val for deployment  │
    │     - candidates: Ranked performance leaderboard of all trials         │
    └────────────────────────────────────────────────────────────────────────┘

Provenance & Theoretical Calibration:
    1. Zero Data Leakage & Uncontaminated Validation:
       When a validation fold (X_val, y_val) is provided, best_estimator is refitted
       strictly on X_train, ensuring that subsequent calls to evaluate_model(best_estimator,
       X_val, y_val) yield true, uninflated out-of-sample generalization metrics.
       best_estimator_full is preserved for final held-out test set deployment.
    2. Scikit-Learn 1.9 Parameter Normalization:
       Automatically detects CalibratedClassifierCV wrappers and translates
       classifier__C into classifier__estimator__C, preventing configuration crashes.
    3. Thread Contention Defense:
       Dynamically clamps inner classifier n_jobs=1 during grid search when GridSearchCV
       operates in parallel (n_jobs != 1), avoiding CPU starvation and cache thrashing.
    4. Macro-F1 Loss Alignment:
       Scoring is locked to Macro-F1 with zero_division=0. Standard accuracy optimization
       heavily discounts Class 0 (only 210 frames, ~5% of dataset); Macro-F1 weights
       all 5 classes equally (20% each), ensuring hyperparameter choices preserve
       high precision and recall on Class 0.

Dependencies:
    - Upstream: ali.src.config (ControlPanel, ModelConfig, ClassifierType, TuningConfig),
                ali.src.models (build_classifier, evaluate_model).
    - Downstream: ali.src.tracker, notebooks, experiment runner scripts.
================================================================================
"""

import copy
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
from sklearn.base import clone
from sklearn.metrics import f1_score, make_scorer
from sklearn.model_selection import GridSearchCV, KFold, PredefinedSplit, StratifiedKFold
from sklearn.pipeline import Pipeline

from ali.src.config import ClassifierType, ControlPanel, ModelConfig, TuningConfig
from ali.src.models import build_classifier


# ==============================================================================
# 1. TUNING RESULT DATACLASS & TELEMETRY
# ==============================================================================

@dataclass
class TuningCandidate:
    """Telemetry record for a single hyperparameter evaluation candidate."""
    rank: int
    mean_score: float
    std_score: float
    params: Dict[str, Any]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "rank": int(self.rank),
            "mean_score": float(self.mean_score),
            "std_score": float(self.std_score),
            "params": {str(k): v for k, v in self.params.items()},
        }


@dataclass
class TuningResult:
    """
    Standardized Telemetry Package for Hyperparameter Search.

    Attributes:
        classifier_type: Classifier architecture tuned.
        best_params: Pipeline-prefixed parameters (e.g. {'classifier__C': 0.1}).
        best_params_clean: Stripped parameters for ModelConfig (e.g. {'svm_c': 0.1}).
        best_score: Peak validation score (Macro-F1).
        best_estimator: Pipeline fitted strictly on X_train (uncontaminated for X_val evaluation).
        best_estimator_full: Optional pipeline refitted on X_train + X_val for final test deployment.
        scoring_metric: Metric used for scoring (default: 'f1_macro').
        candidates: Ranked leaderboard of all tested hyperparameter combinations.
        cv_results: Raw dictionary returned by Scikit-Learn GridSearchCV.cv_results_.
    """
    classifier_type: ClassifierType
    best_params: Dict[str, Any]
    best_params_clean: Dict[str, Any]
    best_score: float
    best_estimator: Pipeline
    best_estimator_full: Optional[Pipeline] = None
    scoring_metric: str = "f1_macro"
    candidates: List[TuningCandidate] = field(default_factory=list)
    cv_results: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        """Converts tuning result to a serializable dictionary for experiment logs."""
        return {
            "classifier_type": self.classifier_type.value,
            "best_params": {str(k): v for k, v in self.best_params.items()},
            "best_params_clean": {str(k): v for k, v in self.best_params_clean.items()},
            "best_score": float(self.best_score),
            "scoring_metric": self.scoring_metric,
            "candidates": [c.to_dict() for c in self.candidates],
        }

    def summary_table(self, top_k: int = 5) -> str:
        """Formats a clean ASCII table of the top candidate configurations."""
        lines = [
            f"╔══════════════════════════════════════════════════════════════════════════════╗",
            f"║ HYPERPARAMETER TUNING LEADERBOARD: {self.classifier_type.value.upper():<42}║",
            f"║ Metric: {self.scoring_metric:<20} Peak Score: {self.best_score:.4f}                          ║",
            f"╠══════╦═══════════════════╦═══════════════════════════════════════════════════╣",
            f"║ Rank ║ Score (Mean±Std)  ║ Parameters                                        ║",
            f"╠══════╬═══════════════════╬═══════════════════════════════════════════════════╣",
        ]
        for c in self.candidates[:top_k]:
            param_str = ", ".join(f"{k.replace('classifier__', '').replace('estimator__', '')}={v}" for k, v in c.params.items())
            if len(param_str) > 49:
                param_str = param_str[:46] + "..."
            score_str = f"{c.mean_score:.4f} ± {c.std_score:.4f}"
            lines.append(f"║ {c.rank:<4} ║ {score_str:<17} ║ {param_str:<49} ║")
        lines.append(f"╚══════╩═══════════════════╩═══════════════════════════════════════════════════╝")
        return "\n".join(lines)


# ==============================================================================
# 2. PARAMETER GRID RESOLUTION & CLEANING
# ==============================================================================

def get_default_param_grid(
    classifier_type: Union[ClassifierType, str],
    config: Optional[Union[TuningConfig, ControlPanel, Any]] = None
) -> Dict[str, List[Any]]:
    """
    Returns the calibrated hyperparameter search grid for a given classifier architecture.

    Args:
        classifier_type: Target classifier (linear_svm, rbf_svm, random_forest, knn, voting).
        config: Optional TuningConfig or ControlPanel to override default grids.

    Returns:
        Dictionary mapping pipeline-prefixed parameter names (e.g. 'classifier__C') to trial values.
    """
    c_type = ClassifierType(classifier_type) if isinstance(classifier_type, str) else classifier_type

    # Extract TuningConfig if embedded inside ControlPanel
    t_cfg = None
    if config is not None:
        if hasattr(config, "tuning"):
            t_cfg = config.tuning
        elif isinstance(config, TuningConfig):
            t_cfg = config

    if c_type == ClassifierType.LINEAR_SVM:
        if t_cfg is not None and hasattr(t_cfg, "linear_svm_grid") and t_cfg.linear_svm_grid:
            return dict(t_cfg.linear_svm_grid)
        return {"classifier__C": [0.01, 0.05, 0.1, 0.5, 1.0, 5.0]}

    elif c_type == ClassifierType.RBF_SVM:
        if t_cfg is not None and hasattr(t_cfg, "rbf_svm_grid") and t_cfg.rbf_svm_grid:
            return dict(t_cfg.rbf_svm_grid)
        return {
            "classifier__C": [1.0, 5.0, 10.0],
            "classifier__gamma": ["scale", 0.01, 0.001],
        }

    elif c_type == ClassifierType.RANDOM_FOREST:
        if t_cfg is not None and hasattr(t_cfg, "rf_grid") and t_cfg.rf_grid:
            return dict(t_cfg.rf_grid)
        return {
            "classifier__n_estimators": [100, 200, 300],
            "classifier__max_depth": [15, 20, 25, None],
        }

    elif c_type == ClassifierType.KNN:
        return {
            "classifier__n_neighbors": [3, 5, 7, 9],
            "classifier__weights": ["uniform", "distance"],
        }

    elif c_type == ClassifierType.VOTING_ENSEMBLE:
        return {
            "classifier__weights": [
                [0.80, 0.20],
                [0.75, 0.25],
                [0.70, 0.30],
                [0.60, 0.40],
            ]
        }

    elif c_type == ClassifierType.XGBOOST:
        return {
            "classifier__n_estimators": [200, 300, 400],
            "classifier__max_depth": [4, 6, 8],
            "classifier__learning_rate": [0.04, 0.06, 0.08]
        }

    elif c_type == ClassifierType.CATBOOST:
        return {
            "classifier__iterations": [200, 300, 400],
            "classifier__depth": [4, 6, 8],
            "classifier__learning_rate": [0.05, 0.07, 0.10]
        }

    elif c_type == ClassifierType.GPU_ENSEMBLE:
        return {
            "classifier__weights": [
                [0.50, 0.30, 0.20],
                [0.45, 0.35, 0.20],
                [0.40, 0.40, 0.20],
                [0.50, 0.25, 0.25]
            ]
        }

    else:
        raise ValueError(f"Unknown classifier_type: {c_type}")


def clean_param_names_for_config(
    params: Dict[str, Any],
    classifier_type: ClassifierType
) -> Dict[str, Any]:
    """
    Translates Scikit-Learn Pipeline parameter keys (e.g. 'classifier__C' or
    'classifier__estimator__C') into ModelConfig field names (e.g. 'svm_c', 'rbf_c').
    """
    clean: Dict[str, Any] = {}
    for k, v in params.items():
        stripped = k.replace("classifier__", "").replace("estimator__", "")
        if classifier_type == ClassifierType.LINEAR_SVM:
            if stripped == "C":
                clean["svm_c"] = float(v)
            elif stripped == "max_iter":
                clean["svm_max_iter"] = int(v)
            else:
                clean[stripped] = v

        elif classifier_type == ClassifierType.RBF_SVM:
            if stripped == "C":
                clean["rbf_c"] = float(v)
            elif stripped == "gamma":
                clean["rbf_gamma"] = v
            else:
                clean[stripped] = v

        elif classifier_type == ClassifierType.RANDOM_FOREST:
            if stripped == "n_estimators":
                clean["rf_n_estimators"] = int(v)
            elif stripped == "max_depth":
                clean["rf_max_depth"] = int(v) if v is not None else None
            else:
                clean[stripped] = v

        elif classifier_type == ClassifierType.VOTING_ENSEMBLE:
            if stripped == "weights":
                clean["voting_weights"] = tuple(float(x) for x in v)
            else:
                clean[stripped] = v

        elif classifier_type == ClassifierType.CATBOOST:
            if stripped == "iterations":
                clean["cb_iterations"] = int(v)
            elif stripped == "depth":
                clean["cb_depth"] = int(v)
            elif stripped == "learning_rate":
                clean["cb_learning_rate"] = float(v)
            elif stripped == "l2_leaf_reg":
                clean["cb_l2_leaf_reg"] = float(v)
            else:
                clean[stripped] = v

        elif classifier_type == ClassifierType.XGBOOST:
            clean[stripped] = v

        else:
            clean[stripped] = v

    return clean


def normalize_param_grid_for_pipeline(
    pipeline: Pipeline,
    param_grid: Dict[str, List[Any]]
) -> Dict[str, List[Any]]:
    """
    Normalizes parameter grid keys to match the exact nesting structure of the pipeline.
    Handles Scikit-Learn 1.9 CalibratedClassifierCV wrapping (classifier__C -> classifier__estimator__C).
    """
    valid_params = set(pipeline.get_params().keys())
    normalized: Dict[str, List[Any]] = {}

    for k, v in param_grid.items():
        if k in valid_params:
            normalized[k] = v
        else:
            # Check if parameter is nested inside an estimator wrapper
            nested_k = k.replace("classifier__", "classifier__estimator__")
            if nested_k in valid_params:
                normalized[nested_k] = v
            else:
                normalized[k] = v

    return normalized


# ==============================================================================
# 3. HYPERPARAMETER SEARCH ENGINE
# ==============================================================================

def tune_hyperparameters(
    pipeline: Pipeline,
    param_grid: Optional[Dict[str, List[Any]]] = None,
    X_train: Optional[np.ndarray] = None,
    y_train: Optional[np.ndarray] = None,
    X_val: Optional[np.ndarray] = None,
    y_val: Optional[np.ndarray] = None,
    cv: Union[int, Any] = 3,
    scoring: str = "f1_macro",
    n_jobs: int = -1,
    verbose: int = 0,
    config: Optional[Union[ControlPanel, ModelConfig, Any]] = None,
    refit_on_train_only: bool = True
) -> TuningResult:
    """
    Executes leak-free hyperparameter grid search scoring Macro-F1.

    Role & Rationale:
        Can operate in two robust validation modes:
        1. Fixed Train/Val Split (Preferred for official course folds):
           If X_val and y_val are provided, uses PredefinedSplit so candidate
           parameters are trained strictly on X_train and evaluated strictly on X_val.
           If refit_on_train_only=True, best_estimator is refitted strictly on X_train,
           preventing X_val contamination and enabling honest validation metric reporting.
        2. K-Fold Cross-Validation:
           If X_val is None, performs StratifiedKFold on (X_train, y_train).

    Mathematical Formulation:
        For each candidate parameter set theta in Theta:
            F1_macro(theta) = (1 / K) * sum_{c=0}^4 F1_c(theta; D_val)
            theta* = argmax_{theta} F1_macro(theta)

    Args:
        pipeline: Scikit-Learn Pipeline encapsulating StandardScaler and classifier.
        param_grid: Dictionary of parameters to explore. If None, default grid is used.
        X_train: Training feature matrix (N_train, D).
        y_train: Training labels (N_train,).
        X_val: Optional validation feature matrix (N_val, D).
        y_val: Optional validation labels (N_val,).
        cv: Cross-validation splits (used when X_val is None). Default: 3.
        scoring: Scoring metric name. Default: 'f1_macro'.
        n_jobs: Multi-core parallelism for parameter trials. Default: -1.
        verbose: Verbosity level for GridSearchCV. Default: 0.
        config: Optional ControlPanel or ModelConfig to determine defaults.
        refit_on_train_only: If True and X_val is provided, refits best_estimator strictly
                             on (X_train, y_train) to guarantee zero validation contamination.

    Returns:
        TuningResult containing the optimal estimator, best parameters, and telemetry.
    """
    if X_train is None or len(X_train) == 0:
        raise ValueError("tune_hyperparameters received empty training features X_train.")
    if y_train is None or len(y_train) == 0:
        raise ValueError("tune_hyperparameters received empty training labels y_train.")

    # Determine classifier type from pipeline final step
    final_step = pipeline.named_steps.get("classifier", pipeline.steps[-1][1])
    c_type = ClassifierType.LINEAR_SVM
    name_lower = type(final_step).__name__.lower()

    if "linearsvc" in name_lower:
        c_type = ClassifierType.LINEAR_SVM
    elif "calibratedclassifier" in name_lower or "svc" in name_lower:
        c_type = ClassifierType.RBF_SVM
    elif "randomforest" in name_lower:
        c_type = ClassifierType.RANDOM_FOREST
    elif "kneighbors" in name_lower:
        c_type = ClassifierType.KNN
    elif "voting" in name_lower:
        c_type = ClassifierType.VOTING_ENSEMBLE
    elif "catboost" in name_lower:
        c_type = ClassifierType.CATBOOST
    elif "xgb" in name_lower:
        c_type = ClassifierType.XGBOOST

    # Resolve parameter grid
    if param_grid is None or len(param_grid) == 0:
        param_grid = get_default_param_grid(c_type, config=config)

    # Normalize parameter keys to match exact pipeline structure (e.g. Scikit-Learn 1.9 Calibrated wrappers)
    norm_param_grid = normalize_param_grid_for_pipeline(pipeline, param_grid)

    # Thread Contention & GPU VRAM Defense:
    # For GPU-based classifiers (CatBoost, XGBoost), enforce n_jobs=1 in GridSearchCV
    # to prevent CUDA out-of-memory errors from concurrent process workers.
    if c_type in (ClassifierType.CATBOOST, ClassifierType.XGBOOST, ClassifierType.GPU_ENSEMBLE):
        n_jobs = 1

    search_pipeline = clone(pipeline)
    if n_jobs != 1 and hasattr(search_pipeline.named_steps.get("classifier"), "n_jobs"):
        try:
            search_pipeline.set_params(classifier__n_jobs=1)
        except Exception:
            pass

    # Configure custom scorer with zero_division=0 to prevent warnings on empty classes
    if scoring == "f1_macro":
        custom_scorer = make_scorer(
            f1_score,
            labels=[0, 1, 2, 3, 4],
            average="macro",
            zero_division=0
        )
    elif scoring == "f1_weighted":
        custom_scorer = make_scorer(
            f1_score,
            labels=[0, 1, 2, 3, 4],
            average="weighted",
            zero_division=0
        )
    else:
        custom_scorer = scoring

    # Mode 1: Fixed Train/Val Split via PredefinedSplit
    has_fixed_val = X_val is not None and y_val is not None and len(X_val) > 0
    if has_fixed_val:
        # PredefinedSplit convention: -1 indicates training fold, 0 indicates validation fold
        X_all = np.vstack([X_train, X_val])
        y_all = np.concatenate([y_train, y_val])
        test_fold = np.concatenate([
            np.full(len(X_train), -1, dtype=int),
            np.zeros(len(X_val), dtype=int)
        ])
        cv_splitter = PredefinedSplit(test_fold)
        search_X, search_y = X_all, y_all
    else:
        # Mode 2: Cross-Validation
        cv_splits = int(cv) if isinstance(cv, int) else 3
        # Class distribution check for StratifiedKFold vs KFold fallback
        class_counts = np.bincount(y_train)
        min_class_count = int(class_counts.min()) if len(class_counts) > 0 else 0
        if min_class_count >= 2:
            eff_splits = max(2, min(cv_splits, min_class_count))
            cv_splitter = StratifiedKFold(n_splits=eff_splits, shuffle=True, random_state=42)
        else:
            eff_splits = max(2, min(cv_splits, len(y_train)))
            cv_splitter = KFold(n_splits=eff_splits, shuffle=True, random_state=42)
        search_X, search_y = X_train, y_train

    grid_search = GridSearchCV(
        estimator=search_pipeline,
        param_grid=norm_param_grid,
        scoring=custom_scorer,
        cv=cv_splitter,
        n_jobs=n_jobs,
        refit=True,
        verbose=verbose,
        return_train_score=False
    )

    grid_search.fit(search_X, search_y)

    # Extract ranked candidate leaderboard
    cv_res = grid_search.cv_results_
    candidates: List[TuningCandidate] = []
    ranks = cv_res["rank_test_score"]
    order = np.argsort(ranks)

    for idx in order:
        candidates.append(TuningCandidate(
            rank=int(ranks[idx]),
            mean_score=float(cv_res["mean_test_score"][idx]),
            std_score=float(cv_res["std_test_score"][idx]),
            params=cv_res["params"][idx]
        ))

    best_p = grid_search.best_params_
    best_p_clean = clean_param_names_for_config(best_p, c_type)

    # Model Refit & Contamination Handling
    if has_fixed_val and refit_on_train_only:
        # best_estimator is refitted strictly on X_train (Zero Contamination)
        best_est_train = clone(pipeline)
        best_est_train.set_params(**best_p)
        best_est_train.fit(X_train, y_train)
        best_estimator = best_est_train
        best_estimator_full = grid_search.best_estimator_  # Refitted on X_train + X_val
    else:
        best_estimator = grid_search.best_estimator_
        best_estimator_full = None

    return TuningResult(
        classifier_type=c_type,
        best_params=best_p,
        best_params_clean=best_p_clean,
        best_score=float(grid_search.best_score_),
        best_estimator=best_estimator,
        best_estimator_full=best_estimator_full,
        scoring_metric=scoring,
        candidates=candidates,
        cv_results=cv_res
    )


# ==============================================================================
# 4. CONFIG INTEGRATION HELPER
# ==============================================================================

def apply_tuning_result_to_config(
    tuning_result: TuningResult,
    config: Union[ModelConfig, ControlPanel]
) -> Union[ModelConfig, ControlPanel]:
    """
    Updates a ModelConfig or ControlPanel with the optimal tuned hyperparameters.

    Args:
        tuning_result: TuningResult returned by tune_hyperparameters().
        config: ModelConfig or ControlPanel instance to update.

    Returns:
        Updated config instance with calibrated optimal parameters.
    """
    model_cfg = config.model if hasattr(config, "model") else config

    for key, val in tuning_result.best_params_clean.items():
        if hasattr(model_cfg, key):
            setattr(model_cfg, key, val)

    return config
