"""
================================================================================
UNIT TESTS: ali.tests.test_models
================================================================================

Automated regression suite verifying Model Factory, Scaler Pipelines & Ensembles:
- Pipeline creation across all 5 ClassifierType values (Linear SVM, RBF SVM, RF, KNN, Voting)
- Zero-leakage StandardScaler and optional PCA encapsulation
- Fit and prediction on synthetic multi-class data (Classes 0, 1, 2, 3, 4)
- Soft probability estimation in VotingClassifier and RBF SVM
- evaluate_model(): Macro-F1, per-class F1 across all 5 classes, 5x5 confusion matrix,
  and row-normalized confusion matrix
- Defensive handling of partial/subset ground truth classes
- Model persistence: save_model(), load_model(), and load_model_with_metadata()
================================================================================
"""

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
from sklearn.pipeline import Pipeline

from ali.src.config import ClassifierType, ControlPanel, ModelConfig
from ali.src.models import (
    EvaluationMetrics,
    build_classifier,
    evaluate_model,
    load_model,
    load_model_with_metadata,
    save_model,
)


def _generate_synthetic_dataset(n_samples: int = 150, n_features: int = 64):
    """Generates synthetic feature matrix and balanced 5-class labels."""
    np.random.seed(42)
    X = np.random.randn(n_samples, n_features).astype(np.float32)
    # Add class-specific offsets to make classes separable
    y = np.array([i % 5 for i in range(n_samples)], dtype=np.int64)
    for c in range(5):
        X[y == c, c * 5 : (c + 1) * 5] += 3.0
    return X, y


def test_build_linear_svm():
    cfg = ModelConfig(classifier_type=ClassifierType.LINEAR_SVM, svm_c=0.1, svm_dual=False)
    pipe = build_classifier(cfg)
    assert isinstance(pipe, Pipeline)
    assert "scaler" in pipe.named_steps
    assert "classifier" in pipe.named_steps
    assert pipe.named_steps["classifier"].C == 0.1
    assert pipe.named_steps["classifier"].dual is False
    assert pipe.named_steps["classifier"].class_weight == "balanced"

    X, y = _generate_synthetic_dataset()
    pipe.fit(X, y)
    preds = pipe.predict(X[:10])
    assert preds.shape == (10,)
    assert set(preds).issubset({0, 1, 2, 3, 4})


def test_build_rbf_svm():
    cfg = ModelConfig(classifier_type=ClassifierType.RBF_SVM, rbf_c=5.0)
    pipe = build_classifier(cfg)
    assert isinstance(pipe, Pipeline)
    assert "classifier" in pipe.named_steps

    X, y = _generate_synthetic_dataset()
    pipe.fit(X, y)
    probs = pipe.predict_proba(X[:5])
    assert probs.shape == (5, 5)
    assert np.allclose(probs.sum(axis=1), 1.0)


def test_build_random_forest():
    cfg = ModelConfig(classifier_type=ClassifierType.RANDOM_FOREST, rf_n_estimators=50, n_jobs=-1)
    pipe = build_classifier(cfg)
    assert isinstance(pipe, Pipeline)
    assert pipe.named_steps["classifier"].n_estimators == 50
    assert pipe.named_steps["classifier"].n_jobs == -1

    X, y = _generate_synthetic_dataset()
    pipe.fit(X, y)
    preds = pipe.predict(X[:10])
    assert len(preds) == 10


def test_build_knn():
    cfg = ModelConfig(classifier_type=ClassifierType.KNN, n_jobs=-1)
    pipe = build_classifier(cfg)
    assert isinstance(pipe, Pipeline)
    assert pipe.named_steps["classifier"].n_neighbors == 5

    X, y = _generate_synthetic_dataset()
    pipe.fit(X, y)
    preds = pipe.predict(X[:10])
    assert len(preds) == 10


def test_build_voting_ensemble():
    cfg = ModelConfig(
        classifier_type=ClassifierType.VOTING_ENSEMBLE,
        voting_weights=(0.75, 0.25),
        n_jobs=-1
    )
    pipe = build_classifier(cfg)
    assert isinstance(pipe, Pipeline)
    voting_clf = pipe.named_steps["classifier"]
    assert voting_clf.voting == "soft"
    assert voting_clf.weights == [0.75, 0.25]
    # VotingClassifier runs with n_jobs=None to avoid nested concurrency with RF
    assert voting_clf.n_jobs is None

    X, y = _generate_synthetic_dataset()
    pipe.fit(X, y)
    probs = pipe.predict_proba(X[:5])
    assert probs.shape == (5, 5)
    assert np.allclose(probs.sum(axis=1), 1.0)


def test_pca_pipeline_inclusion():
    cfg = ModelConfig(classifier_type=ClassifierType.LINEAR_SVM, use_pca=True, pca_n_components=0.90)
    pipe = build_classifier(cfg)
    assert "pca" in pipe.named_steps

    X, y = _generate_synthetic_dataset(n_samples=80, n_features=30)
    pipe.fit(X, y)
    preds = pipe.predict(X[:5])
    assert len(preds) == 5


def test_evaluate_model():
    X, y = _generate_synthetic_dataset(n_samples=100, n_features=30)
    pipe = build_classifier(ModelConfig(classifier_type=ClassifierType.LINEAR_SVM))
    pipe.fit(X, y)

    metrics = evaluate_model(pipe, X, y)
    assert isinstance(metrics, EvaluationMetrics)
    assert 0.0 <= metrics.accuracy <= 1.0
    assert 0.0 <= metrics.f1_macro <= 1.0
    assert 0.0 <= metrics.f1_weighted <= 1.0
    assert metrics.confusion_matrix.shape == (5, 5)
    assert metrics.confusion_matrix_normalized.shape == (5, 5)
    # Row sums of normalized CM should be 1.0 for each present class
    assert np.allclose(metrics.confusion_matrix_normalized.sum(axis=1), 1.0)

    # Verify all 5 classes are strictly mapped in per_class_f1
    assert len(metrics.per_class_f1) == 5
    assert set(metrics.per_class_f1.keys()) == {0, 1, 2, 3, 4}
    assert len(metrics.predictions) == len(y)
    assert isinstance(metrics.report_dict, dict)
    assert isinstance(metrics.report_text, str)

    # Test to_dict() serialization
    m_dict = metrics.to_dict()
    assert "accuracy" in m_dict
    assert "f1_macro" in m_dict
    assert "confusion_matrix" in m_dict
    assert "confusion_matrix_normalized" in m_dict


def test_evaluate_model_partial_classes():
    """Verifies that evaluate_model handles subsets of classes without index misalignment."""
    X, y = _generate_synthetic_dataset(n_samples=100, n_features=30)
    pipe = build_classifier(ModelConfig(classifier_type=ClassifierType.LINEAR_SVM))
    pipe.fit(X, y)

    # Create subset test set containing only classes 0, 1, 3
    mask = np.isin(y, [0, 1, 3])
    X_sub, y_sub = X[mask], y[mask]

    metrics = evaluate_model(pipe, X_sub, y_sub)
    assert metrics.confusion_matrix.shape == (5, 5)
    assert metrics.confusion_matrix_normalized.shape == (5, 5)
    # Classes 0, 1, 3 should have row sum 1.0; classes 2 and 4 should have row sum 0.0
    assert np.isclose(metrics.confusion_matrix_normalized[0].sum(), 1.0)
    assert np.isclose(metrics.confusion_matrix_normalized[1].sum(), 1.0)
    assert np.isclose(metrics.confusion_matrix_normalized[2].sum(), 0.0)
    assert np.isclose(metrics.confusion_matrix_normalized[3].sum(), 1.0)
    assert np.isclose(metrics.confusion_matrix_normalized[4].sum(), 0.0)

    # per_class_f1 must still contain all 5 keys
    assert set(metrics.per_class_f1.keys()) == {0, 1, 2, 3, 4}


def test_model_persistence(tmp_path: Path):
    X, y = _generate_synthetic_dataset(n_samples=60, n_features=20)
    cfg = ModelConfig(classifier_type=ClassifierType.LINEAR_SVM, svm_c=0.2)
    pipe = build_classifier(cfg)
    pipe.fit(X, y)
    orig_preds = pipe.predict(X[:10])

    model_path = tmp_path / "linear_svm_test.joblib"
    saved_path = save_model(pipe, model_path, config=cfg)
    assert saved_path.exists()

    # Load model and verify identical predictions
    loaded_pipe = load_model(saved_path)
    assert isinstance(loaded_pipe, Pipeline)
    loaded_preds = loaded_pipe.predict(X[:10])
    assert np.array_equal(orig_preds, loaded_preds)

    # Verify loaded pipeline has metadata attached
    assert hasattr(loaded_pipe, "metadata_")
    assert loaded_pipe.metadata_ is not None
    assert loaded_pipe.metadata_["svm_c"] == 0.2

    # Verify load_model_with_metadata helper
    pipe_meta, meta = load_model_with_metadata(saved_path)
    assert isinstance(pipe_meta, Pipeline)
    assert meta["svm_c"] == 0.2

    # Test error handling on non-existent file
    error_caught = False
    try:
        load_model(tmp_path / "non_existent.joblib")
    except FileNotFoundError:
        error_caught = True
    assert error_caught


if __name__ == "__main__":
    test_build_linear_svm()
    test_build_rbf_svm()
    test_build_random_forest()
    test_build_knn()
    test_build_voting_ensemble()
    test_pca_pipeline_inclusion()
    test_evaluate_model()
    test_evaluate_model_partial_classes()

    import tempfile
    with tempfile.TemporaryDirectory() as td:
        test_model_persistence(Path(td))

    print("All Model Factory & Evaluation unit tests passed successfully!")
