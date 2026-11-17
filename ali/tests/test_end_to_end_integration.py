"""
================================================================================
TEST SUITE: ali/tests/test_end_to_end_integration.py
================================================================================

Role & Purpose:
    End-to-End Holistic Integration Test Suite.
    Validates that all 11 architectural milestones are seamlessly connected:
    - UserConfig -> ControlPanel -> Pipeline Signature
    - Optical Reading -> Diagnostic Probes -> Targeted Cures -> Canonical Canvas (48x48)
    - Multi-Modal Invariant Feature Extraction (4,048-D) -> Zero-Leakage Pipeline
    - Scikit-Learn Pipeline Fitting -> Metric Evaluation (Macro-F1, Confusion Matrix)
    - Experiment Tracker -> Leaderboard History & Directories
    - Visualization Generation (Pure Matplotlib)
    - Autograder CLI Execution (predict.py)
================================================================================
"""

import csv
from pathlib import Path
import shutil
import subprocess
import sys
import unittest
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import ali.src as asrc


class TestEndToEndIntegration(unittest.TestCase):
    """Holistic End-to-End System Integration Tests."""

    def setUp(self) -> None:
        self.tmp_dir = REPO_ROOT / "ali" / ".cache" / "test_e2e_tmp"
        self.tmp_dir.mkdir(parents=True, exist_ok=True)

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp_dir, ignore_errors=True)

    def test_01_user_config_to_control_panel_and_signature(self) -> None:
        """Verifies UserConfig translates to ControlPanel with deterministic signature."""
        uc = asrc.UserConfig(
            mode="adaptive",
            model="linear_svm",
            use_hog=True,
            signed_hog=True,
            use_color=True,
            use_shape=True,
            use_lbp=False,
            target_size=(48, 48),
            split=1,
            fold=1
        )
        cp = uc.to_control_panel()
        self.assertEqual(cp.mode, asrc.PipelineMode.ADAPTIVE)
        self.assertEqual(cp.classifier_type, asrc.ClassifierType.LINEAR_SVM)
        self.assertEqual(cp.canonical.target_size, (48, 48))
        sig1 = cp.get_pipeline_signature()
        sig2 = cp.get_pipeline_signature()
        self.assertEqual(sig1, sig2)
        self.assertEqual(len(sig1), 12)

    def test_02_optical_flow_diagnostics_cures_and_normalizer(self) -> None:
        """Verifies image reading, diagnostic probes, cures, and 48x48 canvas letterboxing."""
        # Find real dataset images
        img_candidates = list((REPO_ROOT / "data_set").rglob("*.png"))[:5]
        if not img_candidates:
            img_candidates = list((REPO_ROOT / "data_set").rglob("*.jpg"))[:5]
        self.assertTrue(len(img_candidates) > 0, "No dataset images found.")

        raw_imgs = [asrc.safe_read_image(p) for p in img_candidates]
        self.assertTrue(all(img is not None for img in raw_imgs))

        # Probes
        reports = asrc.diagnose_batch(raw_imgs)
        self.assertEqual(len(reports), len(raw_imgs))
        for rep in reports:
            self.assertIsInstance(rep.route_tag, asrc.RouteTag)
            self.assertGreaterEqual(rep.mean_v, 0.0)
            self.assertGreaterEqual(rep.noise_sigma, 0.0)

        # Cures
        cured_imgs = asrc.preprocess_batch(raw_imgs, reports=reports)
        self.assertEqual(len(cured_imgs), len(raw_imgs))

        # Canvas Normalization
        normalizer = asrc.CanonicalNormalizer(asrc.CanonicalConfig(target_size=(48, 48)))
        norm_imgs = [normalizer(img) for img in cured_imgs]
        for norm in norm_imgs:
            self.assertEqual(norm.shape, (48, 48, 3))
            self.assertEqual(norm.dtype, np.uint8)

    def test_03_multi_modal_features_exact_dimensionality(self) -> None:
        """Verifies multi-modal feature vector extraction produces exact 4,048 dimensions."""
        cp = asrc.ControlPanel()
        extractor = asrc.CombinedFeatureExtractor(cp.features, canvas_size=(48, 48))
        self.assertEqual(extractor.feature_dim, 4048)

        # Extract features on dummy canvas
        dummy_canvas = np.full((48, 48, 3), 128, dtype=np.uint8)
        feat = extractor.extract(dummy_canvas)
        self.assertEqual(feat.shape, (4048,))
        self.assertEqual(feat.dtype, np.float32)
        self.assertFalse(np.isnan(feat).any())
        self.assertFalse(np.isinf(feat).any())

    def test_04_pipeline_model_fit_evaluation_and_serialization(self) -> None:
        """Verifies Scikit-Learn Pipeline training, evaluation metrics, and joblib persistence."""
        cp = asrc.ControlPanel()
        pipeline = asrc.build_classifier(cp)

        # Synthetic 5-class training data
        np.random.seed(42)
        n_samples = 50
        X_train = np.random.randn(n_samples, 4048).astype(np.float32)
        y_train = np.array([i % 5 for i in range(n_samples)], dtype=np.int64)

        for c in range(5):
            X_train[y_train == c, c * 50 : (c + 1) * 50] += 3.0

        pipeline.fit(X_train, y_train)

        # Evaluation
        metrics = asrc.evaluate_model(pipeline, X_train, y_train)
        self.assertEqual(metrics.confusion_matrix.shape, (5, 5))
        self.assertEqual(len(metrics.per_class_f1), 5)
        self.assertGreaterEqual(metrics.f1_macro, 0.90)

        # Save and Reload
        model_save_path = self.tmp_dir / "test_model.joblib"
        asrc.save_model(pipeline, model_save_path, metadata={"test": True})
        loaded_pipeline = asrc.load_model(model_save_path)
        self.assertIsNotNone(loaded_pipeline)
        self.assertTrue(hasattr(loaded_pipeline, "metadata_"))

    def test_05_experiment_tracker_and_visualization(self) -> None:
        """Verifies experiment tracker directory resolution and pure Matplotlib visualization."""
        tracker = asrc.ExperimentTracker(base_dir=self.tmp_dir)
        cp = asrc.ControlPanel()
        exp_dir = tracker.get_experiment_dir(cp)
        self.assertTrue(exp_dir.is_dir())
        self.assertTrue(exp_dir.name.startswith("EXP_"))

        # Visualization smoke test
        import matplotlib
        matplotlib.use("Agg")
        cm = np.eye(5, dtype=np.int64) * 20
        per_class_f1 = {c: 1.0 for c in range(5)}
        fig_cm = asrc.plot_confusion_matrix(cm, close_fig=True)
        fig_f1 = asrc.plot_per_class_f1(per_class_f1, close_fig=True)
        self.assertIsNotNone(fig_cm)
        self.assertIsNotNone(fig_f1)

    def test_06_predict_cli_end_to_end(self) -> None:
        """Verifies official autograder CLI entrypoint ali/predict.py."""
        # Find 3 sample images
        img_candidates = list((REPO_ROOT / "data_set").rglob("*.png"))[:3]
        if not img_candidates:
            img_candidates = list((REPO_ROOT / "data_set").rglob("*.jpg"))[:3]

        sample_in_dir = self.tmp_dir / "input_imgs"
        sample_in_dir.mkdir(parents=True, exist_ok=True)
        for p in img_candidates:
            shutil.copy(p, sample_in_dir / p.name)

        out_csv = self.tmp_dir / "predictions.csv"

        cmd = [
            sys.executable,
            str(REPO_ROOT / "ali" / "predict.py"),
            "--input-dir", str(sample_in_dir),
            "--output-csv", str(out_csv)
        ]
        res = subprocess.run(cmd, capture_output=True, text=True)
        self.assertEqual(res.returncode, 0, f"predict.py error: {res.stderr}")
        self.assertTrue(out_csv.is_file())

        with open(out_csv, "r", encoding="utf-8") as f:
            reader = csv.reader(f)
            rows = list(reader)

        self.assertEqual(rows[0], ["file_name", "class"])
        self.assertEqual(len(rows), len(img_candidates) + 1)
        for row in rows[1:]:
            self.assertEqual(len(row), 2)
            self.assertIn(row[1], {"0", "1", "2", "3", "4"})


if __name__ == "__main__":
    unittest.main()

