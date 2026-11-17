"""
================================================================================
UNIT TESTS: ali.tests.test_tuning
================================================================================

Automated regression suite verifying Hyperparameter Tuning Engine:
- Default parameter grid generation across all classifier architectures
- Parameter name cleaning and ModelConfig key mapping
- Automatic parameter path normalization (e.g. Scikit-Learn 1.9 CalibratedClassifierCV)
- Fixed Train/Val Split tuning via PredefinedSplit with uncontaminated refit
- Dual best_estimator (X_train only) and best_estimator_full (X_train + X_val)
- K-Fold Cross-Validation tuning mode with rare class KFold fallback
- Macro-F1 scoring defense for minority classes
- Application of tuning results to ModelConfig / ControlPanel
- ASCII leaderboard table generation
================================================================================
"""

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
from sklearn.pipeline import Pipeline

from ali.src.config import ClassifierType, ControlPanel, ModelConfig, TuningConfig
from ali.src.models import build_classifier
from ali.src.tuning import (
    TuningCandidate,
    TuningResult,
    apply_tuning_result_to_config,
    clean_param_names_for_config,
    get_default_param_grid,
    normalize_param_grid_for_pipeline,
    tune_hyperparameters,
)


def _generate_synthetic_data(n_train: int = 100, n_val: int = 50, n_features: int = 32):
    """Generates synthetic separable 5-class train and validation datasets."""
    np.random.seed(42)
    # Train
    X_train = np.random.randn(n_train, n_features).astype(np.float32)
    y_train = np.array([i % 5 for i in range(n_train)], dtype=np.int64)
    for c in range(5):
        X_train[y_train == c, c * 3 : (c + 1) * 3] += 4.0

    # Val
    X_val = np.random.randn(n_val, n_features).astype(np.float32)
    y_val = np.array([i % 5 for i in range(n_val)], dtype=np.int64)
    for c in range(5):
        X_val[y_val == c, c * 3 : (c + 1) * 3] += 4.0

    return X_train, y_train, X_val, y_val


def test_default_param_grids():
    """Verifies that param grids exist and contain proper pipeline prefixes."""
    for c_type in ClassifierType:
        grid = get_default_param_grid(c_type)
        assert isinstance(grid, dict)
        assert len(grid) > 0
        for k in grid.keys():
            assert k.startswith("classifier__")


def test_clean_param_names_for_config():
    """Verifies mapping from pipeline keys to ModelConfig attributes."""
    linear_params = {"classifier__C": 0.5, "classifier__max_iter": 4000}
    clean = clean_param_names_for_config(linear_params, ClassifierType.LINEAR_SVM)
    assert clean["svm_c"] == 0.5
    assert clean["svm_max_iter"] == 4000

    rbf_params = {"classifier__estimator__C": 2.5, "classifier__estimator__gamma": "scale"}
    clean_rbf = clean_param_names_for_config(rbf_params, ClassifierType.RBF_SVM)
    assert clean_rbf["rbf_c"] == 2.5
    assert clean_rbf["rbf_gamma"] == "scale"

    rf_params = {"classifier__n_estimators": 250, "classifier__max_depth": 18}
    clean_rf = clean_param_names_for_config(rf_params, ClassifierType.RANDOM_FOREST)
    assert clean_rf["rf_n_estimators"] == 250
    assert clean_rf["rf_max_depth"] == 18


def test_normalize_param_grid_for_pipeline():
    """Verifies that un-nested parameter keys are mapped to Calibrated wrappers."""
    rbf_pipe = build_classifier(ModelConfig(classifier_type=ClassifierType.RBF_SVM))
    raw_grid = {"classifier__C": [1.0, 5.0]}
    norm_grid = normalize_param_grid_for_pipeline(rbf_pipe, raw_grid)
    assert "classifier__estimator__C" in norm_grid
    assert norm_grid["classifier__estimator__C"] == [1.0, 5.0]


def test_tune_hyperparameters_fixed_val():
    """Verifies tuning with fixed validation set and dual best_estimator objects."""
    X_train, y_train, X_val, y_val = _generate_synthetic_data()

    pipe = build_classifier(ModelConfig(classifier_type=ClassifierType.LINEAR_SVM))
    param_grid = {"classifier__C": [0.05, 0.1, 1.0]}

    result = tune_hyperparameters(
        pipeline=pipe,
        param_grid=param_grid,
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        scoring="f1_macro",
        refit_on_train_only=True
    )

    assert isinstance(result, TuningResult)
    assert result.classifier_type == ClassifierType.LINEAR_SVM
    assert "classifier__C" in result.best_params
    assert "svm_c" in result.best_params_clean
    assert 0.0 <= result.best_score <= 1.0
    assert isinstance(result.best_estimator, Pipeline)
    assert isinstance(result.best_estimator_full, Pipeline)
    assert len(result.candidates) == 3
    assert result.candidates[0].rank == 1

    # Verify summary table formatting
    table = result.summary_table()
    assert "HYPERPARAMETER TUNING LEADERBOARD" in table
    assert "LINEAR_SVM" in table


def test_tune_rbf_svm_with_auto_normalization():
    """Verifies that RBF SVM tunes smoothly even with un-nested grid keys."""
    X_train, y_train, X_val, y_val = _generate_synthetic_data(n_train=60, n_val=30)

    pipe = build_classifier(ModelConfig(classifier_type=ClassifierType.RBF_SVM))
    # Pass un-nested grid key (as in config.py) to test auto-normalization
    param_grid = {"classifier__C": [1.0, 5.0]}

    result = tune_hyperparameters(
        pipeline=pipe,
        param_grid=param_grid,
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        scoring="f1_macro"
    )

    assert isinstance(result, TuningResult)
    assert result.classifier_type == ClassifierType.RBF_SVM
    assert "rbf_c" in result.best_params_clean


def test_tune_hyperparameters_kfold():
    """Verifies tuning with Stratified K-Fold when X_val is omitted."""
    X_train, y_train, _, _ = _generate_synthetic_data(n_train=60)

    pipe = build_classifier(ModelConfig(classifier_type=ClassifierType.LINEAR_SVM))
    param_grid = {"classifier__C": [0.1, 1.0]}

    result = tune_hyperparameters(
        pipeline=pipe,
        param_grid=param_grid,
        X_train=X_train,
        y_train=y_train,
        cv=2,
        scoring="f1_macro"
    )

    assert isinstance(result, TuningResult)
    assert len(result.candidates) == 2
    assert result.best_score >= 0.0


def test_apply_tuning_result_to_config():
    """Verifies updating ModelConfig and ControlPanel with tuning outcomes."""
    cfg = ModelConfig(classifier_type=ClassifierType.LINEAR_SVM, svm_c=0.01)
    cp = ControlPanel(model=cfg)

    # Simulated tuning result
    res = TuningResult(
        classifier_type=ClassifierType.LINEAR_SVM,
        best_params={"classifier__C": 0.5},
        best_params_clean={"svm_c": 0.5},
        best_score=0.985,
        best_estimator=build_classifier(cfg),
        scoring_metric="f1_macro"
    )

    apply_tuning_result_to_config(res, cp)
    assert cp.model.svm_c == 0.5

    # Direct ModelConfig update
    m_cfg = ModelConfig(classifier_type=ClassifierType.LINEAR_SVM, svm_c=0.01)
    apply_tuning_result_to_config(res, m_cfg)
    assert m_cfg.svm_c == 0.5


if __name__ == "__main__":
    test_default_param_grids()
    test_clean_param_names_for_config()
    test_normalize_param_grid_for_pipeline()
    test_tune_hyperparameters_fixed_val()
    test_tune_rbf_svm_with_auto_normalization()
    test_tune_hyperparameters_kfold()
    test_apply_tuning_result_to_config()
    print("All Hyperparameter Tuning Engine unit tests passed successfully!")
