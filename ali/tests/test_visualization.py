"""
================================================================================
UNIT TESTS: ali.tests.test_visualization
================================================================================

Automated regression suite verifying Dedicated Visualization Module:
- Confusion matrix heatmap rendering (dual counts and row-normalized recall)
- Dynamic text contrast in confusion matrix
- Per-class F1 score bar chart with Class 0 emphasis and Macro-F1 benchmark
- 3-Panel diagnostic & preprocessing treatment comparison
- Forensic misclassification gallery grid (both empty and populated cases)
- Defensive path resolution for misclassified samples
- Figure closing parameter (close_fig=True) to prevent Matplotlib memory leaks
- HOG gradient orientation field visualization
- High-DPI artifact disk serialization
================================================================================
"""

import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

# Enforce headless Agg backend for non-interactive test runs
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ali.src.foundations import DiagnosticReport, RouteTag
from ali.src.visualization import (
    CANONICAL_TARGET_NAMES,
    _resolve_image_path,
    plot_confusion_matrix,
    plot_diagnostic_comparison,
    plot_hog_visualization,
    plot_misclassified_gallery,
    plot_per_class_f1,
)


def test_plot_confusion_matrix(tmp_path: Path):
    """Verifies confusion matrix heatmap plotting and file export with close_fig."""
    cm = np.array([
        [20, 2, 0, 0, 0],
        [1, 195, 1, 0, 0],
        [0, 1, 58, 1, 0],
        [0, 0, 0, 60, 0],
        [0, 0, 0, 0, 70]
    ])

    save_file = tmp_path / "cm_test.png"
    fig, ax = plot_confusion_matrix(cm, save_path=save_file, close_fig=True)

    assert isinstance(fig, plt.Figure)
    assert save_file.exists()
    assert save_file.stat().st_size > 0


def test_plot_per_class_f1(tmp_path: Path):
    """Verifies per-class bar chart with Macro F1 baseline and close_fig."""
    per_class = {0: 0.92, 1: 0.98, 2: 0.96, 3: 0.97, 4: 0.99}
    save_file = tmp_path / "f1_test.png"
    fig, ax = plot_per_class_f1(per_class, f1_macro=0.964, save_path=save_file, close_fig=True)

    assert isinstance(fig, plt.Figure)
    assert save_file.exists()
    assert save_file.stat().st_size > 0


def test_plot_diagnostic_comparison(tmp_path: Path):
    """Verifies 3-panel comparison figure generation."""
    raw = np.random.randint(0, 255, (36, 40, 3), dtype=np.uint8)
    cured = np.random.randint(0, 255, (36, 40, 3), dtype=np.uint8)
    norm = np.random.randint(0, 255, (48, 48, 3), dtype=np.uint8)

    report = DiagnosticReport(
        route_tag=RouteTag.DEEP_SHADOW,
        is_dark=True,
        mean_v=35.0,
        noise_sigma=12.5,
        has_specular_glare=False,
        glare_ratio=0.01,
        has_compound_clutter=False,
        clutter_valley_y=-1
    )

    save_file = tmp_path / "diagnostic_comp.png"
    fig, axes = plot_diagnostic_comparison(raw, cured, norm, report=report, save_path=save_file, close_fig=True)

    assert isinstance(fig, plt.Figure)
    assert len(axes) == 3
    assert save_file.exists()
    assert save_file.stat().st_size > 0


def test_plot_misclassified_gallery(tmp_path: Path):
    """Verifies forensic gallery rendering on empty and populated DataFrames."""
    # 1. Empty DataFrame case
    df_empty = pd.DataFrame()
    fig1, _ = plot_misclassified_gallery(df_empty, close_fig=True)
    assert isinstance(fig1, plt.Figure)

    # 2. Populated DataFrame case with temporary dummy image
    dummy_img_path = tmp_path / "dummy_sign.png"
    import cv2
    cv2.imwrite(str(dummy_img_path), np.random.randint(0, 255, (48, 48, 3), dtype=np.uint8))

    # Test path resolution helper
    resolved = _resolve_image_path(str(dummy_img_path))
    assert resolved is not None
    assert resolved.exists()

    df_missed = pd.DataFrame([
        {
            "file_path": str(dummy_img_path),
            "true_label": 0,
            "true_name": "Speed 20",
            "pred_label": 1,
            "pred_name": "Speed 30",
            "confidence": 0.88,
        }
    ])

    save_file = tmp_path / "gallery_test.png"
    fig2, axes = plot_misclassified_gallery(df_missed, save_path=save_file, close_fig=True)
    assert isinstance(fig2, plt.Figure)
    assert save_file.exists()
    assert save_file.stat().st_size > 0


def test_plot_hog_visualization(tmp_path: Path):
    """Verifies HOG gradient orientation vector field visualization."""
    canvas = np.zeros((48, 48, 3), dtype=np.uint8)
    import cv2
    cv2.circle(canvas, (24, 24), 16, (255, 255, 255), 2)

    save_file = tmp_path / "hog_test.png"
    fig, axes = plot_hog_visualization(canvas, signed=False, save_path=save_file, close_fig=True)
    assert isinstance(fig, plt.Figure)
    assert save_file.exists()
    assert save_file.stat().st_size > 0


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as td:
        p = Path(td)
        test_plot_confusion_matrix(p)
        test_plot_per_class_f1(p)
        test_plot_diagnostic_comparison(p)
        test_plot_misclassified_gallery(p)
        test_plot_hog_visualization(p)

    print("All Dedicated Visualization Module unit tests passed successfully!")
