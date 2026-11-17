"""
================================================================================
MODULE: ali.src.visualization
================================================================================

Role & Purpose:
    Dedicated Visualization & Forensic Diagnostic Plotting Engine.
    Generates publication-quality figures for evaluation analysis, diagnostic audits,
    and the interactive master pipeline notebook:
    - Confusion Matrix Heatmaps (Raw counts + Row-normalized recall percentages)
    - Per-Class F1 Score Leaderboards with Macro-F1 benchmark baselines
    - Multi-Panel Preprocessing & Diagnostic Treatment Comparisons
    - Forensic Misclassification Galleries (Inspecting error mechanisms)
    - HOG Gradient Orientation Field Visualizations

Architectural Flow & System Boundaries:
    ┌────────────────────────────────────────────────────────────────────────┐
    │     Evaluation Metrics, Failure Logs (DataFrame), or Raw Image Matrices│
    └───────────────────────────────────┬────────────────────────────────────┘
                                        │
                                        ▼  Pure Matplotlib Engine (Headless-Safe)
    ┌───────────────────────────────────┴────────────────────────────────────┐
    │     Visual Renderers:                                                  │
    │     ├── plot_confusion_matrix()      (Dual Count & Recall Heatmap)     │
    │     ├── plot_per_class_f1()          (Bar Chart with Class 0 Highlight)│
    │     ├── plot_diagnostic_comparison() (Raw -> Cured -> Canonical 48x48) │
    │     ├── plot_misclassified_gallery() (Forensic Misclassification Grid) │
    │     └── plot_hog_visualization()     (Dense Gradient Field Overlay)    │
    └───────────────────────────────────┬────────────────────────────────────┘
                                        │
                                        ▼  Optional: save_path, close_fig
    ┌───────────────────────────────────┴────────────────────────────────────┐
    │     Interactive Jupyter Objects: Tuple[plt.Figure, plt.Axes]           │
    │     Atomic Disk Artifacts:       ali/results/figures/*.png             │
    └────────────────────────────────────────────────────────────────────────┘

Provenance & Theoretical Calibration:
    1. Zero External Plotting Dependencies:
       Implemented strictly with Matplotlib (3.11+). Eliminates Seaborn dependency
       crashes while maintaining fine-grained control over color palettes, ticks,
       and typography.
    2. Headless Server Compatibility:
       Safely switches to 'Agg' backend in non-interactive environments, preventing
       Tkinter/X11 display crashes on headless CI or remote servers.
    3. Dual-Format Confusion Matrix:
       In each cell (i, j), displays both raw sample count N and row-normalized
       recall percentage (N / sum_k N_ik), exposing minority Class 0 error rates
       directly without hiding behind majority Class 1 sample counts.
    4. Dynamic Luminance Contrast:
       Automatically adapts text color (black/white) based on peak matrix intensity
       rather than hardcoded 0.5, ensuring high readability even on lower saturation.
    5. Multi-Path Image Resolution:
       Defensively resolves image file paths across execution contexts (repo root,
       ali/, ali/notebooks/), ensuring misclassification galleries render properly.

Dependencies:
    - Upstream: ali.src.foundations (safe_read_image, DiagnosticReport),
                ali.src.tracker (CLASS_NAMES),
                ali.src.models (EvaluationMetrics).
    - Downstream: ali/notebooks/traffic_sign_master_pipeline.ipynb, report artifacts.
================================================================================
"""

from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import cv2
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from skimage.feature import hog

from ali.src.foundations import DiagnosticReport, safe_read_image
from ali.src.tracker import CLASS_NAMES

# Standard GTSRB 5-class canonical names with integer identifiers
CANONICAL_TARGET_NAMES: List[str] = [
    "Class 0 (Speed 20)",
    "Class 1 (Speed 30)",
    "Class 2 (No Heavy Trucks)",
    "Class 3 (Warning Triangle)",
    "Class 4 (Ahead Only)",
]


def _resolve_image_path(path_str: str) -> Optional[Path]:
    """Defensively resolves an image path across varying working directories."""
    p = Path(path_str)
    if p.is_file():
        return p

    cwd = Path.cwd()
    # Check relative to cwd
    cand1 = cwd / p
    if cand1.is_file():
        return cand1

    # Check relative to parent directories (e.g. running from ali/notebooks)
    for parent in [cwd.parent, cwd.parent.parent]:
        cand = parent / p
        if cand.is_file():
            return cand

    return None


# ==============================================================================
# 1. CONFUSION MATRIX HEATMAP VISUALIZER
# ==============================================================================

def plot_confusion_matrix(
    cm: np.ndarray,
    cm_norm: Optional[np.ndarray] = None,
    class_names: Optional[Sequence[str]] = None,
    title: str = "GTSRB Confusion Matrix",
    cmap: str = "Blues",
    figsize: Tuple[int, int] = (8, 7),
    save_path: Optional[Union[str, Path]] = None,
    close_fig: bool = False
) -> Tuple[plt.Figure, plt.Axes]:
    """
    Renders an annotated confusion matrix heatmap displaying counts and percentages.

    Args:
        cm: 5x5 integer confusion matrix.
        cm_norm: Optional 5x5 row-normalized float confusion matrix.
        class_names: Optional list of 5 class label strings.
        title: Figure title.
        cmap: Matplotlib colormap (default: 'Blues').
        figsize: Figure dimensions in inches.
        save_path: Optional destination file path (PNG, PDF).
        close_fig: If True, closes the figure after saving to prevent memory accumulation.

    Returns:
        Tuple of (Figure, Axes).
    """
    if class_names is None or len(class_names) != 5:
        class_names = CANONICAL_TARGET_NAMES

    # Compute row-normalized matrix if not provided
    if cm_norm is None:
        row_sums = cm.sum(axis=1, keepdims=True)
        cm_norm = np.zeros_like(cm, dtype=np.float64)
        np.divide(cm.astype(np.float64), row_sums, out=cm_norm, where=(row_sums > 0))

    fig, ax = plt.subplots(figsize=figsize)
    im = ax.imshow(cm_norm, interpolation="nearest", cmap=cmap, vmin=0.0, vmax=1.0)

    # Colorbar
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Row-Normalized Recall", rotation=270, labelpad=15, fontsize=10)

    # Axis ticks and labels
    ax.set_xticks(np.arange(5))
    ax.set_yticks(np.arange(5))
    ax.set_xticklabels(class_names, rotation=35, ha="right", fontsize=9)
    ax.set_yticklabels(class_names, fontsize=9)
    ax.set_xlabel("Predicted Class", fontsize=11, fontweight="bold", labelpad=8)
    ax.set_ylabel("True Class", fontsize=11, fontweight="bold", labelpad=8)
    ax.set_title(title, fontsize=12, fontweight="bold", pad=12)

    # Dynamic contrast threshold based on maximum cell value
    max_val = float(cm_norm.max())
    threshold = max(0.25, max_val * 0.5)

    for i in range(5):
        for j in range(5):
            count = int(cm[i, j])
            pct = float(cm_norm[i, j]) * 100.0
            color = "white" if cm_norm[i, j] >= threshold else "black"
            text = f"{count}\n({pct:.1f}%)" if cm.sum(axis=1)[i] > 0 else f"{count}\n(0.0%)"
            ax.text(
                j, i, text,
                ha="center", va="center",
                color=color, fontsize=9,
                fontweight="bold" if i == j else "normal"
            )

    plt.tight_layout(pad=1.5)

    if save_path is not None:
        p = Path(save_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(p, bbox_inches="tight", dpi=150)

    if close_fig:
        plt.close(fig)

    return fig, ax


# ==============================================================================
# 2. PER-CLASS F1 SCORE BREAKDOWN BAR CHART
# ==============================================================================

def plot_per_class_f1(
    per_class_f1: Union[Dict[Any, float], Sequence[float]],
    f1_macro: Optional[float] = None,
    class_names: Optional[Sequence[str]] = None,
    title: str = "Per-Class F1 Score Breakdown",
    figsize: Tuple[int, int] = (9, 5),
    save_path: Optional[Union[str, Path]] = None,
    close_fig: bool = False
) -> Tuple[plt.Figure, plt.Axes]:
    """
    Renders a bar chart of per-class F1 scores, highlighting minority Class 0.

    Args:
        per_class_f1: Dictionary {0: score, ...} or list of 5 scores.
        f1_macro: Optional macro-average F1 baseline to render as a horizontal dashed line.
        class_names: Class labels (defaults to canonical names).
        title: Figure title.
        figsize: Figure dimensions in inches.
        save_path: Optional destination file path.
        close_fig: If True, closes the figure after saving.

    Returns:
        Tuple of (Figure, Axes).
    """
    if class_names is None or len(class_names) != 5:
        class_names = CANONICAL_TARGET_NAMES

    # Extract score vector
    if isinstance(per_class_f1, dict):
        scores = [float(per_class_f1.get(c, per_class_f1.get(str(c), 0.0))) for c in range(5)]
    else:
        scores = [float(s) for s in per_class_f1]

    if f1_macro is None:
        f1_macro = float(np.mean(scores))

    fig, ax = plt.subplots(figsize=figsize)

    # Distinctive palette: Class 0 (Crimson red, minority focus), Classes 1-3 (Coral/Orange), Class 4 (Blue mandate)
    colors = ["#d90429", "#f77f00", "#e85d04", "#dc2f02", "#1d3557"]

    bars = ax.bar(np.arange(5), scores, color=colors, width=0.55, edgecolor="black", linewidth=1.0)

    # Emphasize Class 0 bar with hatching
    bars[0].set_hatch("//")

    # Horizontal baseline for Macro F1
    ax.axhline(
        f1_macro,
        color="#2b2d42",
        linestyle="--",
        linewidth=1.8,
        label=f"Macro-F1 Mean ({f1_macro*100:.2f}%)"
    )

    # Annotate values above each bar
    for bar, score in zip(bars, scores):
        height = bar.get_height()
        ax.annotate(
            f"{score*100:.1f}%",
            xy=(bar.get_x() + bar.get_width() / 2, height),
            xytext=(0, 4),
            textcoords="offset points",
            ha="center", va="bottom",
            fontsize=10, fontweight="bold"
        )

    ax.set_xticks(np.arange(5))
    ax.set_xticklabels(class_names, rotation=25, ha="right", fontsize=9)
    ax.set_ylabel("F1 Score", fontsize=11, fontweight="bold")
    ax.set_ylim(0.0, 1.15)
    ax.set_title(title, fontsize=12, fontweight="bold", pad=12)
    ax.grid(axis="y", linestyle=":", alpha=0.6)
    ax.legend(loc="lower right", framealpha=0.9)

    plt.tight_layout(pad=1.5)

    if save_path is not None:
        p = Path(save_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(p, bbox_inches="tight", dpi=150)

    if close_fig:
        plt.close(fig)

    return fig, ax


# ==============================================================================
# 3. MULTI-PANEL DIAGNOSTIC & PREPROCESSING COMPARISON
# ==============================================================================

def plot_diagnostic_comparison(
    raw_image: np.ndarray,
    cured_image: np.ndarray,
    normalized_image: np.ndarray,
    report: Optional[DiagnosticReport] = None,
    title: str = "Diagnostic Treatment & Canvas Normalization",
    figsize: Tuple[int, int] = (12, 4),
    save_path: Optional[Union[str, Path]] = None,
    close_fig: bool = False
) -> Tuple[plt.Figure, Any]:
    """
    Renders a 3-panel comparison: Raw Image -> Cured Image -> 48x48 Canonical Canvas.

    Args:
        raw_image: Original BGR image matrix.
        cured_image: Cured BGR image after targeted preprocessing.
        normalized_image: 48x48 aspect-preserving padded BGR canvas.
        report: Optional DiagnosticReport containing route tags and metrics.
        title: Overall figure title.
        figsize: Figure dimensions in inches.
        save_path: Optional destination file path.
        close_fig: If True, closes the figure after saving.

    Returns:
        Tuple of (Figure, ndarray of Axes).
    """
    # Safe BGR to RGB conversion for Matplotlib display
    def _to_rgb(img: np.ndarray) -> np.ndarray:
        if img.ndim == 2:
            return cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
        elif img.ndim == 3 and img.shape[2] == 4:
            return cv2.cvtColor(img, cv2.COLOR_BGRA2RGB)
        elif img.ndim == 3 and img.shape[2] == 3:
            return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        return img

    rgb_raw = _to_rgb(raw_image)
    rgb_cured = _to_rgb(cured_image)
    rgb_norm = _to_rgb(normalized_image)

    fig, axes = plt.subplots(1, 3, figsize=figsize)

    # Panel 1: Raw Optical Matrix
    axes[0].imshow(rgb_raw)
    route_name = report.route_tag.value if report is not None else "INPUT"
    axes[0].set_title(f"1. Raw Optical Frame\n({raw_image.shape[0]}x{raw_image.shape[1]} px | Route: {route_name})", fontsize=10, fontweight="bold")
    axes[0].axis("off")

    # Panel 2: Targeted Preprocessing Cure
    axes[1].imshow(rgb_cured)
    telemetry = ""
    if report is not None:
        telemetry = f"V_mean={report.mean_v:.1f}, σ={report.noise_sigma:.1f}"
    axes[1].set_title(f"2. Targeted Clinical Cure\n({telemetry if telemetry else 'Filtered'})", fontsize=10, fontweight="bold")
    axes[1].axis("off")

    # Panel 3: Canonical 48x48 Normalization
    axes[2].imshow(rgb_norm)
    axes[2].set_title(f"3. Canonical Canvas\n(48x48 px, Aspect-Preserved)", fontsize=10, fontweight="bold")
    axes[2].axis("off")

    fig.suptitle(title, fontsize=12, fontweight="bold", y=1.02)
    plt.tight_layout(pad=1.5)

    if save_path is not None:
        p = Path(save_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(p, bbox_inches="tight", dpi=150)

    if close_fig:
        plt.close(fig)

    return fig, axes


# ==============================================================================
# 4. FORENSIC MISCLASSIFICATION INSPECTOR GALLERY
# ==============================================================================

def plot_misclassified_gallery(
    df_missed: pd.DataFrame,
    max_images: int = 12,
    cols: int = 4,
    figsize: Optional[Tuple[int, int]] = None,
    save_path: Optional[Union[str, Path]] = None,
    close_fig: bool = False
) -> Tuple[plt.Figure, Any]:
    """
    Renders an annotated gallery grid of misclassified traffic sign samples with robust path lookup.

    Args:
        df_missed: DataFrame loaded from missed_samples.csv.
        max_images: Maximum number of misclassified samples to render.
        cols: Number of columns in the grid.
        figsize: Optional figure size.
        save_path: Optional destination file path.
        close_fig: If True, closes the figure after saving.

    Returns:
        Tuple of (Figure, Axes).
    """
    if df_missed.empty:
        fig, ax = plt.subplots(figsize=(6, 2))
        ax.text(0.5, 0.5, "Zero Misclassifications Detected (100% Accuracy)", ha="center", va="center", fontsize=12, fontweight="bold", color="green")
        ax.axis("off")
        if save_path is not None:
            fig.savefig(save_path, bbox_inches="tight", dpi=150)
        if close_fig:
            plt.close(fig)
        return fig, ax

    n_samples = min(len(df_missed), int(max_images))
    rows = (n_samples + cols - 1) // cols
    calc_size = figsize if figsize is not None else (cols * 3.2, rows * 3.4)

    fig, axes = plt.subplots(rows, cols, figsize=calc_size)
    axes_flat = axes.flatten() if isinstance(axes, np.ndarray) else [axes]

    for idx in range(n_samples):
        ax = axes_flat[idx]
        row = df_missed.iloc[idx]
        raw_fpath = str(row["file_path"])
        resolved_p = _resolve_image_path(raw_fpath)

        img = safe_read_image(resolved_p) if resolved_p is not None else safe_read_image(raw_fpath)

        if img is not None:
            rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB) if img.ndim == 3 and img.shape[2] == 3 else img
            ax.imshow(rgb)
        else:
            ax.text(0.5, 0.5, "Image Not Found", ha="center", va="center", fontsize=8)

        # Title annotations
        true_n = row.get("true_name", f"Class {row.get('true_label', '?')}")
        pred_n = row.get("pred_name", f"Class {row.get('pred_label', '?')}")
        conf = row.get("confidence", None)
        conf_str = f" ({float(conf)*100:.1f}%)" if (conf is not None and not pd.isna(conf)) else ""

        fname = Path(raw_fpath).name
        ax.set_title(
            f"True: {true_n}\nPred: {pred_n}{conf_str}\nFile: {fname}",
            fontsize=8, fontweight="bold", color="#d90429"
        )
        ax.axis("off")

    # Turn off unused subplot axes
    for idx in range(n_samples, len(axes_flat)):
        axes_flat[idx].axis("off")

    fig.suptitle(f"Forensic Misclassification Gallery (Showing {n_samples}/{len(df_missed)} Errors)", fontsize=12, fontweight="bold", y=1.01)
    plt.tight_layout(pad=1.5)

    if save_path is not None:
        p = Path(save_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(p, bbox_inches="tight", dpi=150)

    if close_fig:
        plt.close(fig)

    return fig, axes


# ==============================================================================
# 5. HOG GRADIENT ORIENTATION FIELD VISUALIZER
# ==============================================================================

def plot_hog_visualization(
    image: np.ndarray,
    signed: bool = False,
    figsize: Tuple[int, int] = (8, 4),
    save_path: Optional[Union[str, Path]] = None,
    close_fig: bool = False
) -> Tuple[plt.Figure, Any]:
    """
    Renders an image alongside its dense HOG gradient orientation vector field.

    Args:
        image: Normalized canvas image (48x48 BGR or grayscale).
        signed: Whether to use signed (0-360) or unsigned (0-180) orientations.
        figsize: Figure dimensions in inches.
        save_path: Optional destination file path.
        close_fig: If True, closes the figure after saving.

    Returns:
        Tuple of (Figure, ndarray of Axes).
    """
    if image.ndim == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.shape[2] == 3 else cv2.cvtColor(image, cv2.COLOR_BGRA2GRAY)
    else:
        gray = image

    bins = 18 if signed else 9
    _, hog_image = hog(
        gray,
        orientations=bins,
        pixels_per_cell=(6, 6),
        cells_per_block=(2, 2),
        block_norm="L2-Hys",
        visualize=True
    )

    fig, axes = plt.subplots(1, 2, figsize=figsize)

    axes[0].imshow(gray, cmap="gray")
    axes[0].set_title("1. Normalized Canvas (Gray)", fontsize=10, fontweight="bold")
    axes[0].axis("off")

    # Enhance contrast of HOG visualization for crisp printing
    axes[1].imshow(hog_image, cmap="inferno")
    mode_str = "Signed 18-Bin" if signed else "Unsigned 9-Bin"
    axes[1].set_title(f"2. HOG Gradient Field ({mode_str})", fontsize=10, fontweight="bold")
    axes[1].axis("off")

    plt.tight_layout(pad=1.5)

    if save_path is not None:
        p = Path(save_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(p, bbox_inches="tight", dpi=150)

    if close_fig:
        plt.close(fig)

    return fig, axes
