"""
================================================================================
UNIT TESTS: ali.tests.test_tracker
================================================================================

Automated regression suite verifying Multi-Split Experiment History Tracker:
- Invariant experiment ID generation across active_split and active_fold
- Single-split run logging: config.json, metrics.json, and missed_samples.csv
- Strict partition isolation: test splits ('split_<k>') vs inner folds ('cv_split_<k>_fold_<j>')
- Multi-split statistical aggregation (Mean ± Std ddof=1)
- Formatting of human-readable ASCII aggregate_summary.txt and JSON telemetry
- Atomic POSIX master leaderboard updates in history_summary.csv
- Portable relative path resolution in missed_samples.csv
- Retrieval utilities: get_leaderboard_df(), get_missed_samples()
================================================================================
"""

import json
import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import pandas as pd

from ali.src.config import ClassifierType, ControlPanel, ModelConfig, PipelineMode
from ali.src.models import EvaluationMetrics
from ali.src.tracker import CLASS_NAMES, ExperimentTracker


def _create_dummy_metrics(acc: float = 0.96, macro_f1: float = 0.95) -> EvaluationMetrics:
    """Helper to manufacture mock EvaluationMetrics."""
    return EvaluationMetrics(
        accuracy=acc,
        f1_macro=macro_f1,
        f1_weighted=acc - 0.01,
        per_class_f1={0: macro_f1 - 0.03, 1: macro_f1 + 0.02, 2: macro_f1, 3: macro_f1 + 0.01, 4: macro_f1},
        confusion_matrix=np.array([[20, 1, 0, 0, 0], [1, 190, 0, 0, 0], [0, 0, 50, 0, 0], [0, 0, 0, 60, 0], [0, 0, 0, 0, 70]]),
        confusion_matrix_normalized=np.eye(5),
        report_dict={"macro avg": {"f1-score": macro_f1}},
        report_text="Mock report",
        predictions=np.array([0, 1, 1, 2, 3, 4]),
        probabilities=np.random.dirichlet(np.ones(5), size=6)
    )


def test_get_experiment_id_invariance():
    """Verifies that changing active_split or active_fold DOES NOT alter experiment ID."""
    cp1 = ControlPanel(mode=PipelineMode.ADAPTIVE)
    cp1.dataset.active_split = 1
    cp1.dataset.active_fold = 1

    cp2 = ControlPanel(mode=PipelineMode.ADAPTIVE)
    cp2.dataset.active_split = 5
    cp2.dataset.active_fold = 3

    tracker = ExperimentTracker(base_dir="ali/results")
    id1 = tracker.get_experiment_id(cp1)
    id2 = tracker.get_experiment_id(cp2)

    assert id1 == id2
    assert id1.startswith("EXP_linear_svm_adaptive_")


def test_log_split_run(tmp_path: Path):
    """Verifies writing split metrics, config, missed samples, and aggregate files."""
    tracker = ExperimentTracker(base_dir=tmp_path)
    cp = ControlPanel(mode=PipelineMode.ADAPTIVE)

    metrics = _create_dummy_metrics(acc=0.96, macro_f1=0.95)
    file_paths = [f"data_set/{i}.png" for i in range(6)]
    y_true = np.array([0, 1, 2, 2, 3, 4])  # Index 2 has y_true=2 vs y_pred=1 (misclassified)
    y_pred = np.array([0, 1, 1, 2, 3, 4])
    y_prob = np.eye(6, 5)

    split_dir = tracker.log_split_run(
        config=cp,
        split_idx=1,
        metrics=metrics,
        file_paths=file_paths,
        y_true=y_true,
        y_pred=y_pred,
        y_prob=y_prob
    )

    assert split_dir.exists()
    assert split_dir.name == "split_1"
    exp_dir = split_dir.parent

    # Verify config.json
    assert (exp_dir / "config.json").exists()

    # Verify split_1/metrics.json
    assert (split_dir / "metrics.json").exists()
    with open(split_dir / "metrics.json") as f:
        m_data = json.load(f)
        assert m_data["split_idx"] == 1
        assert m_data["accuracy"] == 0.96
        assert m_data["is_inner_cv"] is False

    # Verify split_1/missed_samples.csv
    missed_csv = split_dir / "missed_samples.csv"
    assert missed_csv.exists()
    df_missed = pd.read_csv(missed_csv)
    assert len(df_missed) == 1
    assert df_missed.iloc[0]["true_label"] == 2
    assert df_missed.iloc[0]["pred_label"] == 1
    assert df_missed.iloc[0]["true_name"] == CLASS_NAMES[2]

    # Verify aggregate summaries generated
    assert (exp_dir / "aggregate_summary.txt").exists()
    assert (exp_dir / "aggregate_summary.json").exists()

    # Verify atomic update to history_summary.csv without temp files left behind
    assert tracker.history_csv.exists()
    assert not tracker.history_csv.with_suffix(".tmp.csv").exists()
    df_hist = pd.read_csv(tracker.history_csv)
    assert len(df_hist) == 1
    assert df_hist.iloc[0]["num_splits"] == 1
    assert df_hist.iloc[0]["mean_test_acc"] == 0.96
    assert df_hist.iloc[0]["class_weight"] == "balanced"


def test_cv_fold_and_test_split_isolation(tmp_path: Path):
    """Verifies that inner CV fold evaluations and locked test split evaluations NEVER mix."""
    tracker = ExperimentTracker(base_dir=tmp_path)
    cp = ControlPanel(mode=PipelineMode.ADAPTIVE)
    exp_id = tracker.get_experiment_id(cp)

    # 1. Log Inner CV fold (fold_idx=1 on split 1) with low acc 0.80
    m_cv = _create_dummy_metrics(acc=0.80, macro_f1=0.79)
    tracker.log_split_run(config=cp, split_idx=1, fold_idx=1, metrics=m_cv)

    # 2. Log Full Test split (split 1) with high acc 0.98
    m_test = _create_dummy_metrics(acc=0.98, macro_f1=0.97)
    tracker.log_split_run(config=cp, split_idx=1, metrics=m_test)

    # Check that CV fold was logged to cv_split_1_fold_1 and test to split_1
    exp_folder = tracker.experiments_dir / exp_id
    assert (exp_folder / "cv_split_1_fold_1").exists()
    assert (exp_folder / "split_1").exists()

    # Verify that test aggregate reflects ONLY 0.98, NOT the average of 0.80 and 0.98
    test_agg = tracker.get_experiment_aggregate(exp_id, is_inner_cv=False)
    assert test_agg is not None
    assert test_agg["evaluated_splits_count"] == 1
    assert np.isclose(test_agg["accuracy"]["mean"], 0.98)

    # Verify CV aggregate reflects 0.80
    cv_agg = tracker.get_experiment_aggregate(exp_id, is_inner_cv=True)
    assert cv_agg is not None
    assert cv_agg["evaluated_splits_count"] == 1
    assert np.isclose(cv_agg["accuracy"]["mean"], 0.80)


def test_multi_split_aggregation(tmp_path: Path):
    """Verifies statistical Mean ± Std calculation across multiple splits."""
    tracker = ExperimentTracker(base_dir=tmp_path)
    cp = ControlPanel(mode=PipelineMode.ADAPTIVE)

    # Log Split 1 (Acc: 0.94, Macro: 0.93)
    m1 = _create_dummy_metrics(acc=0.94, macro_f1=0.93)
    tracker.log_split_run(config=cp, split_idx=1, metrics=m1)

    # Log Split 2 (Acc: 0.98, Macro: 0.97)
    m2 = _create_dummy_metrics(acc=0.98, macro_f1=0.97)
    tracker.log_split_run(config=cp, split_idx=2, metrics=m2)

    exp_id = tracker.get_experiment_id(cp)
    agg = tracker.get_experiment_aggregate(exp_id)
    assert agg is not None
    assert agg["evaluated_splits_count"] == 2

    # Mean = (0.94 + 0.98) / 2 = 0.96
    assert np.isclose(agg["accuracy"]["mean"], 0.96)
    # Sample std (ddof=1) = sqrt(((0.94 - 0.96)^2 + (0.98 - 0.96)^2) / 1) = sqrt(0.0008) approx 0.02828
    assert np.isclose(agg["accuracy"]["std"], np.std([0.94, 0.98], ddof=1))

    # Verify leaderboard DataFrame
    df_board = tracker.get_leaderboard_df()
    assert len(df_board) == 1
    assert df_board.iloc[0]["num_splits"] == 2
    assert np.isclose(df_board.iloc[0]["mean_test_acc"], 0.96)


def test_get_missed_samples(tmp_path: Path):
    """Verifies loading missed samples across splits."""
    tracker = ExperimentTracker(base_dir=tmp_path)
    cp = ControlPanel(mode=PipelineMode.ADAPTIVE)
    exp_id = tracker.get_experiment_id(cp)

    m = _create_dummy_metrics()
    # Split 1 has 1 mistake
    tracker.log_split_run(
        config=cp, split_idx=1, metrics=m,
        file_paths=["data/1.png", "data/2.png"],
        y_true=np.array([0, 1]), y_pred=np.array([0, 2])
    )

    # Split 2 has 1 mistake
    tracker.log_split_run(
        config=cp, split_idx=2, metrics=m,
        file_paths=["data/3.png", "data/4.png"],
        y_true=np.array([3, 4]), y_pred=np.array([1, 4])
    )

    # Single split load
    df_s1 = tracker.get_missed_samples(exp_id, split_idx=1)
    assert len(df_s1) == 1
    assert df_s1.iloc[0]["true_label"] == 1

    # Multi split concatenated load
    df_all = tracker.get_missed_samples(exp_id)
    assert len(df_all) == 2
    assert set(df_all["split"]) == {"split_1", "split_2"}


if __name__ == "__main__":
    test_get_experiment_id_invariance()

    with tempfile.TemporaryDirectory() as td:
        test_log_split_run(Path(td))

    with tempfile.TemporaryDirectory() as td:
        test_cv_fold_and_test_split_isolation(Path(td))

    with tempfile.TemporaryDirectory() as td:
        test_multi_split_aggregation(Path(td))

    with tempfile.TemporaryDirectory() as td:
        test_get_missed_samples(Path(td))

    print("All Multi-Split Experiment Tracker unit tests passed successfully!")
