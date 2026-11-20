"""
================================================================================
MODULE: ali.src.tracker
================================================================================

Role & Purpose:
    Multi-Split Experiment History Tracker & Forensic Evaluation Repository.
    Groups benchmark evaluations across all 10 GTSRB splits under unified experiment
    signatures (EXP_<model>_<mode>_<sig>), logs granular confusion matrices and
    misclassification logs, computes aggregate Mean ± Std metrics, and maintains
    the master benchmark leaderboard in ali/results/history_summary.csv.

Architectural Flow & System Boundaries:
    ┌────────────────────────────────────────────────────────────────────────┐
    │     Evaluation Run: ControlPanel, Split Index (1..10), EvaluationMetrics│
    │     Sample Diagnostics: file_paths, y_true, y_pred, y_prob (optional)  │
    └───────────────────────────────────┬────────────────────────────────────┘
                                        │
                                        ▼  get_experiment_id(config)
    ┌───────────────────────────────────┴────────────────────────────────────┐
    │     Invariant Pipeline Directory: ali/results/experiments/             │
    │     └── EXP_<model>_<mode>_<signature>/                                │
    │         ├── config.json          (Immutable Pipeline Snapshot)         │
    │         ├── split_1/             (Official Locked Test Set Run)        │
    │         │   ├── metrics.json     (Accuracy, Macro-F1, Confusion Matrix)│
    │         │   └── missed_samples.csv (Granular Forensic Failure Log)     │
    │         ├── split_2/ ... split_10/                                     │
    │         ├── cv_split_1_fold_1/   (Inner CV Validation Folds)           │
    │         ├── aggregate_summary.txt (Formatted Multi-Split ASCII Report) │
    │         └── aggregate_summary.json (Machine-Readable Aggregate Metrics)│
    └───────────────────────────────────┬────────────────────────────────────┘
                                        │
                                        ▼  Atomic POSIX File Replacement
    ┌───────────────────────────────────┴────────────────────────────────────┐
    │     Master Benchmark Leaderboard: ali/results/history_summary.csv      │
    │     (Ranked side-by-side comparison across models, modes, and features)│
    └────────────────────────────────────────────────────────────────────────┘

Provenance & Theoretical Calibration:
    1. Invariant Signature Grouping:
       Keyed by ControlPanel.get_pipeline_signature(), which excludes active_split
       and active_fold. All 10 split evaluations for the exact same vision pipeline
       naturally land inside the same experiment directory, enabling true cross-split
       Mean ± Std calculation.
    2. Test Split vs Inner CV Fold Isolation:
       Distinguishes official locked test evaluations ('split_<k>') from development
       inner cross-validation folds ('cv_split_<k>_fold_<j>'). Prevents averaging test
       scores with validation folds.
    3. Atomic POSIX Filesystem Writes:
       Leaderboard updates write to a temporary file before atomic renaming, preventing
       CSV corruption or truncation during concurrent executions.
    4. Portable Relative Paths:
       Resolves misclassified sample paths relative to repository root, ensuring
       missed_samples.csv remains portable across environments and autograders.

Dependencies:
    - Upstream: ali.src.config (ControlPanel, ModelConfig, ClassifierType),
                ali.src.models (EvaluationMetrics).
    - Downstream: ali.src.visualization, notebooks, course submission reports.
================================================================================
"""

import datetime
import hashlib
import json
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

from ali.src.config import ClassifierType, ControlPanel, ModelConfig
from ali.src.models import EvaluationMetrics


# Canonical human-readable class names for forensic logs
CLASS_NAMES: Dict[int, str] = {
    0: "Speed 20",
    1: "Speed 30",
    2: "No Heavy Trucks",
    3: "Warning Triangle",
    4: "Ahead Only",
}


# ==============================================================================
# 1. EXPERIMENT TRACKER ENGINE
# ==============================================================================

class ExperimentTracker:
    """
    Centralized Experiment Logging & Multi-Split Benchmark Tracking Engine.

    Attributes:
        base_dir: Root directory for results ('ali/results').
        experiments_dir: Subdirectory storing per-experiment trees ('ali/results/experiments').
        history_csv: Path to master leaderboard CSV ('ali/results/history_summary.csv').
    """

    def __init__(
        self,
        base_dir: Union[str, Path] = "ali/results",
        results_root: Optional[Union[str, Path]] = None
    ) -> None:
        effective_dir = results_root if results_root is not None else base_dir
        self.base_dir = Path(effective_dir)
        self.experiments_dir = self.base_dir / "experiments"
        self.experiments_dir.mkdir(parents=True, exist_ok=True)
        self.history_csv = self.base_dir / "history_summary.csv"

    def get_experiment_id(self, config: Any) -> str:
        """
        Derives the deterministic, split-invariant directory name for an experiment.

        Format:
            EXP_<model_type>_<pipeline_mode>_<pipeline_signature>
            Example: EXP_linear_svm_adaptive_a1b2c3d4e5f6
        """
        # 1. Model Name
        if hasattr(config, "model") and hasattr(config.model, "classifier_type"):
            model_name = config.model.classifier_type.value
        elif hasattr(config, "classifier_type"):
            model_name = config.classifier_type.value
        else:
            model_name = "model"

        # 2. Pipeline Mode Name
        if hasattr(config, "mode"):
            mode_name = config.mode.value if hasattr(config.mode, "value") else str(config.mode)
        else:
            mode_name = "adaptive"

        # 3. Pipeline Signature (strictly invariant across splits & folds)
        if hasattr(config, "get_pipeline_signature"):
            sig = config.get_pipeline_signature()
        elif hasattr(config, "to_dict"):
            d = config.to_dict()
            filt = {k: v for k, v in d.items() if k not in ("dataset", "active_split", "active_fold")}
            sig = hashlib.md5(json.dumps(filt, sort_keys=True).encode("utf-8")).hexdigest()[:12]
        else:
            sig = hashlib.md5(str(config).encode("utf-8")).hexdigest()[:12]

        return f"EXP_{model_name}_{mode_name}_{sig}"

    def get_experiment_dir(self, config: Any) -> Path:
        """
        Resolves the dedicated Path directory for an experiment tree.
        """
        exp_id = self.get_experiment_id(config)
        d = self.experiments_dir / exp_id
        d.mkdir(parents=True, exist_ok=True)
        return d

    def log_split_run(
        self,
        config: Union[ControlPanel, Any],
        split_idx: int,
        metrics: Union[EvaluationMetrics, Dict[str, Any]],
        file_paths: Optional[Sequence[Union[str, Path]]] = None,
        y_true: Optional[np.ndarray] = None,
        y_pred: Optional[np.ndarray] = None,
        y_prob: Optional[np.ndarray] = None,
        missed_df: Optional[pd.DataFrame] = None,
        fold_idx: Optional[int] = None,
        test_df: Optional[pd.DataFrame] = None,
        is_cv_fold: bool = False
    ) -> Path:
        """
        Logs evaluation metrics and forensic failure analysis for a single split or fold.

        Args:
            config: ControlPanel or configuration dataclass snapshot.
            split_idx: Integer split index (1 through 10).
            metrics: EvaluationMetrics instance or dictionary of computed metrics.
            file_paths: Optional sequence of image file paths corresponding to evaluated samples.
            y_true: Optional ground truth labels (N,).
            y_pred: Optional predicted labels (N,).
            y_prob: Optional predicted probabilities (N, 5).
            missed_df: Precomputed DataFrame of missed samples (optional).
            fold_idx: Optional validation fold index (if evaluated on an inner CV fold).
            test_df: Optional test dataframe with 'filepath' and 'label' columns.
            is_cv_fold: Optional boolean flag indicating whether this is a development CV fold.

        Returns:
            Path to the created split results directory.
        """
        if test_df is not None:
            if file_paths is None and "filepath" in test_df.columns:
                file_paths = test_df["filepath"].tolist()
            if y_true is None and "label" in test_df.columns:
                y_true = np.array(test_df["label"].tolist(), dtype=np.int64)
        exp_id = self.get_experiment_id(config)
        exp_folder = self.experiments_dir / exp_id
        exp_folder.mkdir(parents=True, exist_ok=True)

        # 1. Save or verify immutable configuration snapshot
        cfg_path = exp_folder / "config.json"
        if not cfg_path.exists():
            cfg_dict = config.to_dict() if hasattr(config, "to_dict") else asdict(config)
            with open(cfg_path, "w") as f:
                json.dump(cfg_dict, f, indent=2)

        # 2. Strict Partition Isolation:
        # Full test set runs: 'split_{split_idx}'
        # Inner CV fold runs: 'cv_split_{split_idx}_fold_{fold_idx}'
        is_inner_cv = fold_idx is not None
        if is_inner_cv:
            split_name = f"cv_split_{split_idx}_fold_{fold_idx}"
        else:
            split_name = f"split_{split_idx}"

        split_folder = exp_folder / split_name
        split_folder.mkdir(parents=True, exist_ok=True)

        # 3. Format and serialize metrics.json
        if isinstance(metrics, EvaluationMetrics):
            m_dict = metrics.to_dict()
        else:
            m_dict = dict(metrics)

        # Ensure confusion matrix is serializable
        if "confusion_matrix" in m_dict and isinstance(m_dict["confusion_matrix"], np.ndarray):
            m_dict["confusion_matrix"] = m_dict["confusion_matrix"].tolist()
        if "confusion_matrix_normalized" in m_dict and isinstance(m_dict["confusion_matrix_normalized"], np.ndarray):
            m_dict["confusion_matrix_normalized"] = m_dict["confusion_matrix_normalized"].tolist()

        m_dict["split_idx"] = int(split_idx)
        if fold_idx is not None:
            m_dict["fold_idx"] = int(fold_idx)
        m_dict["is_inner_cv"] = bool(is_inner_cv)
        m_dict["logged_at"] = datetime.datetime.now().isoformat()

        with open(split_folder / "metrics.json", "w") as f:
            json.dump(m_dict, f, indent=2)

        # 4. Generate & Save Granular Forensic Missed Samples CSV with portable paths
        if missed_df is not None:
            missed_df.to_csv(split_folder / "missed_samples.csv", index=False)
        elif file_paths is not None and y_true is not None and y_pred is not None:
            df_missed = self._build_missed_dataframe(file_paths, y_true, y_pred, y_prob)
            df_missed.to_csv(split_folder / "missed_samples.csv", index=False)

        # 5. Compute & Update Multi-Split Aggregate Telemetry
        self._update_aggregate_summary(exp_folder, config, is_inner_cv=is_inner_cv)

        return split_folder

    def _build_missed_dataframe(
        self,
        file_paths: Sequence[Union[str, Path]],
        y_true: np.ndarray,
        y_pred: np.ndarray,
        y_prob: Optional[np.ndarray] = None
    ) -> pd.DataFrame:
        """Constructs a detailed forensic DataFrame of misclassified samples with portable paths."""
        records: List[Dict[str, Any]] = []
        y_true_arr = np.asarray(y_true).flatten()
        y_pred_arr = np.asarray(y_pred).flatten()
        n = min(len(file_paths), len(y_true_arr), len(y_pred_arr))
        cwd = Path.cwd().resolve()

        for idx in range(n):
            true_c = int(y_true_arr[idx])
            pred_c = int(y_pred_arr[idx])
            if true_c != pred_c:
                # Convert path to portable relative representation when possible
                p_obj = Path(file_paths[idx])
                try:
                    rel_p = str(p_obj.resolve().relative_to(cwd))
                except Exception:
                    rel_p = str(p_obj)

                rec: Dict[str, Any] = {
                    "file_path": rel_p,
                    "true_label": true_c,
                    "true_name": CLASS_NAMES.get(true_c, f"Class {true_c}"),
                    "pred_label": pred_c,
                    "pred_name": CLASS_NAMES.get(pred_c, f"Class {pred_c}"),
                }
                if y_prob is not None and idx < len(y_prob):
                    probs = y_prob[idx]
                    rec["confidence"] = float(np.max(probs))
                    rec["true_prob"] = float(probs[true_c]) if true_c < len(probs) else 0.0
                records.append(rec)

        if not records:
            return pd.DataFrame(columns=["file_path", "true_label", "true_name", "pred_label", "pred_name", "confidence", "true_prob"])

        return pd.DataFrame(records)

    def _update_aggregate_summary(
        self,
        exp_folder: Path,
        config: Any,
        is_inner_cv: bool = False
    ) -> Dict[str, Any]:
        """
        Aggregates metrics across evaluated splits strictly isolating locked test runs
        from inner cross-validation folds. Updates aggregate reports and history_summary.csv.
        """
        # Filter directories strictly based on partition type
        if is_inner_cv:
            target_dirs = sorted([d for d in exp_folder.iterdir() if d.is_dir() and d.name.startswith("cv_split_")])
            out_txt_name = "aggregate_cv_summary.txt"
            out_json_name = "aggregate_cv_summary.json"
        else:
            target_dirs = sorted([d for d in exp_folder.iterdir() if d.is_dir() and d.name.startswith("split_") and not d.name.startswith("cv_")])
            out_txt_name = "aggregate_summary.txt"
            out_json_name = "aggregate_summary.json"

        if not target_dirs:
            return {}

        accuracies: List[float] = []
        macro_f1s: List[float] = []
        weighted_f1s: List[float] = []
        per_class_f1s: Dict[int, List[float]] = {c: [] for c in range(5)}

        for sd in target_dirs:
            m_path = sd / "metrics.json"
            if m_path.exists():
                try:
                    with open(m_path, "r") as f:
                        m = json.load(f)
                    if "accuracy" in m:
                        accuracies.append(float(m["accuracy"]))
                    if "f1_macro" in m:
                        macro_f1s.append(float(m["f1_macro"]))
                    if "f1_weighted" in m:
                        weighted_f1s.append(float(m["f1_weighted"]))
                    if "per_class_f1" in m:
                        for c_str, score in m["per_class_f1"].items():
                            c_int = int(c_str)
                            if c_int in per_class_f1s:
                                per_class_f1s[c_int].append(float(score))
                except Exception:
                    continue

        k = len(accuracies)
        if k == 0:
            return {}

        # Statistical Aggregates (ddof=1 sample standard deviation if k > 1, else 0.0)
        mean_acc = float(np.mean(accuracies))
        std_acc = float(np.std(accuracies, ddof=1)) if k > 1 else 0.0

        mean_macro = float(np.mean(macro_f1s))
        std_macro = float(np.std(macro_f1s, ddof=1)) if k > 1 else 0.0

        mean_weighted = float(np.mean(weighted_f1s))
        std_weighted = float(np.std(weighted_f1s, ddof=1)) if k > 1 else 0.0

        class_stats: Dict[int, Dict[str, float]] = {}
        for c in range(5):
            scores = per_class_f1s[c]
            if scores:
                class_stats[c] = {
                    "mean": float(np.mean(scores)),
                    "std": float(np.std(scores, ddof=1)) if len(scores) > 1 else 0.0,
                }
            else:
                class_stats[c] = {"mean": 0.0, "std": 0.0}

        agg_dict: Dict[str, Any] = {
            "experiment_id": exp_folder.name,
            "is_inner_cv": is_inner_cv,
            "evaluated_splits_count": k,
            "evaluated_splits": [d.name for d in target_dirs],
            "accuracy": {"mean": mean_acc, "std": std_acc},
            "f1_macro": {"mean": mean_macro, "std": std_macro},
            "f1_weighted": {"mean": mean_weighted, "std": std_weighted},
            "per_class_f1": {
                c: {
                    "name": CLASS_NAMES[c],
                    "mean": class_stats[c]["mean"],
                    "std": class_stats[c]["std"],
                }
                for c in range(5)
            },
            "updated_at": datetime.datetime.now().isoformat(),
        }

        # 1. Write JSON Telemetry
        with open(exp_folder / out_json_name, "w") as f:
            json.dump(agg_dict, f, indent=2)

        # 2. Write human-readable ASCII summary
        title_str = "CV VALIDATION AGGREGATE" if is_inner_cv else "OFFICIAL TEST BENCHMARK"
        txt_lines = [
            f"╔══════════════════════════════════════════════════════════════════════════════╗",
            f"║ EXPERIMENT {title_str}: {exp_folder.name:<39}║",
            f"╠══════════════════════════════════════════════════════════════════════════════╣",
            f"║ Evaluated Partitions: {k:<6} Folders: {', '.join(d.name for d in target_dirs):<42}║",
            f"╠══════════════════════════════════════════════════════════════════════════════╣",
            f"║ Mean Accuracy:       {mean_acc*100:6.2f}% ± {std_acc*100:5.2f}%                                      ║",
            f"║ Macro-F1 (Primary):  {mean_macro*100:6.2f}% ± {std_macro*100:5.2f}%                                      ║",
            f"║ Weighted-F1:         {mean_weighted*100:6.2f}% ± {std_weighted*100:5.2f}%                                      ║",
            f"╠══════════════════════════════════════════════════════════════════════════════╣",
            f"║ PER-CLASS F1 BREAKDOWN (Mean ± Std):                                         ║",
        ]
        for c in range(5):
            c_name = CLASS_NAMES[c]
            c_mean = class_stats[c]["mean"] * 100
            c_std = class_stats[c]["std"] * 100
            txt_lines.append(f"║   Class {c} ({c_name:<18}): {c_mean:6.2f}% ± {c_std:5.2f}%                              ║")
        txt_lines.append(f"╚══════════════════════════════════════════════════════════════════════════════╝")

        with open(exp_folder / out_txt_name, "w") as f:
            f.write("\n".join(txt_lines) + "\n")

        # 3. Update master history_summary.csv leaderboard (for official test set evaluations)
        if not is_inner_cv:
            self._update_master_history_csv(exp_folder.name, config, agg_dict)

        return agg_dict

    def _update_master_history_csv(
        self,
        exp_id: str,
        config: Any,
        agg: Dict[str, Any]
    ) -> None:
        """
        Appends or updates a row for exp_id in ali/results/history_summary.csv using
        atomic POSIX file replacement to prevent data truncation.
        """
        # Extract features configuration flags
        f_cfg = getattr(config, "features", None)
        c_cfg = getattr(config, "canonical", None)
        m_cfg = getattr(config, "model", None)

        target_size_str = str(getattr(c_cfg, "target_size", "(48, 48)")) if c_cfg else "(48, 48)"
        use_hog = getattr(f_cfg, "use_hog", True) if f_cfg else True
        signed_hog = getattr(f_cfg, "signed_hog", False) if f_cfg else False
        use_color = getattr(f_cfg, "use_color_hist", True) if f_cfg else True
        use_shape = getattr(f_cfg, "use_shape_geometry", True) if f_cfg else True
        use_lbp = getattr(f_cfg, "use_lbp", False) if f_cfg else False
        class_weight = getattr(m_cfg, "class_weight", "balanced") if m_cfg else "balanced"

        # Defensive lookup for per-class F1 (handles integer keys and JSON string keys)
        def _get_f1(c: int) -> float:
            entry = agg.get("per_class_f1", {}).get(c, agg.get("per_class_f1", {}).get(str(c), {}))
            return round(float(entry.get("mean", 0.0)), 4)

        row: Dict[str, Any] = {
            "experiment_id": exp_id,
            "classifier": getattr(m_cfg, "classifier_type", "linear_svm").value if hasattr(getattr(m_cfg, "classifier_type", None), "value") else str(getattr(m_cfg, "classifier_type", "linear_svm")),
            "pipeline_mode": getattr(config, "mode", "adaptive").value if hasattr(getattr(config, "mode", None), "value") else str(getattr(config, "mode", "adaptive")),
            "canvas_size": target_size_str,
            "class_weight": class_weight,
            "use_hog": use_hog,
            "signed_hog": signed_hog,
            "use_color": use_color,
            "use_shape": use_shape,
            "use_lbp": use_lbp,
            "num_splits": agg["evaluated_splits_count"],
            "mean_test_acc": round(agg["accuracy"]["mean"], 4),
            "std_test_acc": round(agg["accuracy"]["std"], 4),
            "mean_macro_f1": round(agg["f1_macro"]["mean"], 4),
            "std_macro_f1": round(agg["f1_macro"]["std"], 4),
            "class0_f1_mean": _get_f1(0),
            "class1_f1_mean": _get_f1(1),
            "class2_f1_mean": _get_f1(2),
            "class3_f1_mean": _get_f1(3),
            "class4_f1_mean": _get_f1(4),
            "updated_at": agg["updated_at"],
        }

        if self.history_csv.exists() and self.history_csv.stat().st_size > 0:
            try:
                df = pd.read_csv(self.history_csv)
                if "experiment_id" in df.columns and exp_id in df["experiment_id"].values:
                    # Update existing row
                    idx = df[df["experiment_id"] == exp_id].index[0]
                    for k, v in row.items():
                        df.at[idx, k] = v
                else:
                    # Append new row
                    df = pd.concat([df, pd.DataFrame([row])], ignore_index=True)
            except Exception:
                df = pd.DataFrame([row])
        else:
            df = pd.DataFrame([row])

        # Sort leaderboard by mean_macro_f1 descending
        if "mean_macro_f1" in df.columns:
            df = df.sort_values(by="mean_macro_f1", ascending=False)

        # Atomic POSIX file replacement: write to temp file then atomic rename
        tmp_csv = self.history_csv.with_suffix(".tmp.csv")
        df.to_csv(tmp_csv, index=False)
        tmp_csv.replace(self.history_csv)

    def get_leaderboard_df(self) -> pd.DataFrame:
        """Returns the master leaderboard DataFrame sorted by Macro-F1."""
        if not self.history_csv.exists():
            return pd.DataFrame()
        return pd.read_csv(self.history_csv)

    def get_experiment_aggregate(
        self,
        exp_id: str,
        is_inner_cv: bool = False
    ) -> Optional[Dict[str, Any]]:
        """Reads aggregate summary JSON for a given experiment ID."""
        json_name = "aggregate_cv_summary.json" if is_inner_cv else "aggregate_summary.json"
        target = self.experiments_dir / exp_id / json_name
        if not target.exists():
            return None
        with open(target, "r") as f:
            return json.load(f)

    def get_missed_samples(
        self,
        exp_id: str,
        split_idx: Optional[int] = None
    ) -> pd.DataFrame:
        """
        Loads forensic missed samples across one or all splits of an experiment.

        Args:
            exp_id: Experiment identifier string.
            split_idx: If specified, loads only split_<split_idx>/missed_samples.csv.
                       If None, concatenates missed samples across all splits.
        """
        exp_folder = self.experiments_dir / exp_id
        if not exp_folder.exists():
            return pd.DataFrame()

        if split_idx is not None:
            csv_path = exp_folder / f"split_{split_idx}" / "missed_samples.csv"
            return pd.read_csv(csv_path) if csv_path.exists() else pd.DataFrame()

        dfs: List[pd.DataFrame] = []
        for sd in sorted(exp_folder.iterdir()):
            if sd.is_dir() and sd.name.startswith("split_") and not sd.name.startswith("cv_"):
                csv_p = sd / "missed_samples.csv"
                if csv_p.exists():
                    try:
                        d = pd.read_csv(csv_p)
                        d["split"] = sd.name
                        dfs.append(d)
                    except Exception:
                        pass

        if not dfs:
            return pd.DataFrame()
        return pd.concat(dfs, ignore_index=True)
