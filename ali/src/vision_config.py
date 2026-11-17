"""
================================================================================
MODULE: ali.src.vision_config
================================================================================

Role & Purpose:
    Calibrated Computer Vision & Feature Engineering Constants.
    Encapsulates all empirical thresholds, bilateral filter sigmas, CLAHE clip
    limits, morphological structuring elements, and hyperparameter search spaces
    derived and validated across the 6,960 forensic EDA samples.

Architectural Flow & System Boundaries:
    ┌────────────────────────────────────────────────────────┐
    │                 Calibrated Vision Engine               │
    ├───────────────────────────┬────────────────────────────┤
    │  IllnessProbesConfig      │  FilterConfig              │
    │  - Noise MAD (12.0)       │  - Bilateral (d=5, σ=45/85)│
    │  - Dark ratio (0.25)      │  - CLAHE (clip 2.0 / 3.2)  │
    │  - Specular glare (0.003) │  - Gamma LUT (0.65)        │
    │  - Valley cut (0.70)      │  - Dual Red & Blue bands   │
    ├───────────────────────────┼────────────────────────────┤
    │  FeatureGeometryConfig    │  TuningGridConfig          │
    │  - HOG (6x6 cells, 2x2 blk│  - Linear SVM C candidates │
    │  - HSV Color (8x8x8 bins) │  - RBF SVM C/gamma         │
    │  - LBP (59 uniform, 4x4)  │  - RF estimators & depth   │
    └───────────────────────────┴────────────────────────────┘

Dependencies:
    - Upstream: None.
    - Downstream: ali.src.config, ali.src.diagnostics, ali.src.preprocessing,
                  ali.src.features, ali.src.tuning.
================================================================================
"""

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Tuple


# ==============================================================================
# 1. OPTICAL ILLNESS PROBES CALIBRATION (EDA Part 3 & Part 4)
# ==============================================================================

@dataclass
class IllnessProbesConfig:
    """
    Empirical thresholds for forensic optical illness detection probes.

    Provenance & Mathematical Basis (from EDA Part 3 & Part 4):
        - dark_ratio_thresh: Fraction of grayscale pixels < 40 triggering shadow cure.
        - dark_mean_v_thresh: Mean HSV Value channel below which sign is severely underexposed.
        - noise_mad_thresh: Median Absolute Deviation (MAD) of Laplacian variance for noise sigma.
        - specular_glare_ratio_thresh: Ratio of white saturated border pixels (V > 215, S < 50).
        - compound_clutter_dim_thresh: Maximum pixel dimension where warning triangle co-mounts.
        - compound_bimodal_peak_thresh: Minimum vertical red projection peak for secondary signs.
        - compound_valley_ratio_thresh: Ratio between projection valley and peak.
    """
    dark_ratio_thresh: float = 0.25
    dark_mean_v_thresh: float = 65.0
    noise_mad_thresh: float = 12.0
    specular_glare_ratio_thresh: float = 0.003
    compound_clutter_dim_thresh: int = 34
    compound_bimodal_peak_thresh: int = 12
    compound_valley_ratio_thresh: float = 0.70

    def __post_init__(self) -> None:
        if not (0.0 <= self.dark_ratio_thresh <= 1.0):
            raise ValueError(f"dark_ratio_thresh must be in [0.0, 1.0], got {self.dark_ratio_thresh}")
        if not (0.0 <= self.dark_mean_v_thresh <= 255.0):
            raise ValueError(f"dark_mean_v_thresh must be in [0.0, 255.0], got {self.dark_mean_v_thresh}")
        if self.noise_mad_thresh < 0.0:
            raise ValueError(f"noise_mad_thresh cannot be negative, got {self.noise_mad_thresh}")
        if not (0.0 <= self.specular_glare_ratio_thresh <= 1.0):
            raise ValueError(f"specular_glare_ratio_thresh must be in [0.0, 1.0], got {self.specular_glare_ratio_thresh}")


# ==============================================================================
# 2. FILTER & SEGMENTATION CALIBRATION (EDA Part 5)
# ==============================================================================

class DenoiseMethod(str, Enum):
    """Spatial smoothing and sensor noise suppression filter type."""
    BILATERAL = "bilateral"
    GAUSSIAN = "gaussian"
    MEDIAN = "median"
    NONE = "none"


class ContrastMethod(str, Enum):
    """Dynamic range and luminance contrast expansion method."""
    CLAHE = "clahe"
    GAMMA = "gamma"
    HIST_EQ = "hist_eq"
    NONE = "none"


@dataclass
class FilterConfig:
    """
    Hyperparameters for targeted optical filtering and morphological segmentation.

    Provenance & Calibration (from EDA Part 5):
        - bilateral_d: Pixel neighborhood diameter for bilateral filter (d=5).
        - bilateral_sigma_clean: Spatial & range sigma for standard daylight signs (45.0).
        - bilateral_sigma_heavy: Elevated sigma for deep shadow / high-noise recovery (85.0).
        - clahe_clip_clean: CLAHE clip limit for standard daylight (clip=2.0).
        - clahe_clip_shadow: Elevated CLAHE clip limit for shadow stroke recovery (clip=3.2).
        - clahe_grid_size: Tile grid dimensions for local equalization (8, 8).
        - gamma_lut_value: Gamma expansion coefficient for shadow recovery (gamma=0.65).
        - red_s_min_daylight / shadow: Saturation floor for OpenCV dual red wraparound.
        - red_v_min_daylight / shadow: Value floor for OpenCV dual red wraparound.
        - blue_h_band: Hue range [100, 130] for Class 4 Ahead-Only mandate signs.
        - glare_upscale_factor: Bicubic upscale factor (4.0x) for closing fractured rings.
        - glare_close_kernel_size: Elliptical kernel size (5x5) for convex hull fusion.
    """
    denoise_method: DenoiseMethod = DenoiseMethod.BILATERAL
    bilateral_d: int = 5
    bilateral_sigma_clean: float = 45.0
    bilateral_sigma_heavy: float = 85.0

    contrast_method: ContrastMethod = ContrastMethod.CLAHE
    clahe_clip_clean: float = 2.0
    clahe_clip_shadow: float = 3.2
    clahe_grid_size: Tuple[int, int] = (8, 8)
    gamma_lut_value: float = 0.65

    red_s_min_daylight: int = 50
    red_v_min_daylight: int = 40
    red_s_min_shadow: int = 35
    red_v_min_shadow: int = 30

    blue_h_band: Tuple[int, int] = (100, 130)
    blue_s_min: int = 60
    blue_v_min: int = 45

    glare_upscale_factor: float = 4.0
    glare_close_kernel_size: int = 5
    crop_compound_clutter: bool = False
    auto_gamma_darkness: bool = True
    darkness_gamma_threshold: float = 40.0

    def __post_init__(self) -> None:
        if isinstance(self.denoise_method, str):
            self.denoise_method = DenoiseMethod(self.denoise_method)
        if isinstance(self.contrast_method, str):
            self.contrast_method = ContrastMethod(self.contrast_method)
        if isinstance(self.clahe_grid_size, (list, tuple)):
            self.clahe_grid_size = (int(self.clahe_grid_size[0]), int(self.clahe_grid_size[1]))
        if isinstance(self.blue_h_band, (list, tuple)):
            self.blue_h_band = (int(self.blue_h_band[0]), int(self.blue_h_band[1]))


# ==============================================================================
# 3. FEATURE GEOMETRY SPECIFICATION
# ==============================================================================

@dataclass
class FeatureGeometryConfig:
    """
    Geometric cell dimensions and histogram bin counts.

    Defaults:
        - hog_cell_size: (6, 6) -> Exactly 8x8 cells on 48x48 canvas.
        - hog_cells_per_block: (2, 2) -> 12x12 px block.
        - hog_block_stride: (1, 1) -> 1-cell stride (7x7 blocks = 49 blocks).
        - color_hist_bins: (8, 8, 8) in HSV space (512 bins).
        - lbp_grid: (4, 4) spatial cells (16 cells * 59 patterns = 944 dims).
    """
    hog_cell_size: Tuple[int, int] = (6, 6)
    hog_cells_per_block: Tuple[int, int] = (2, 2)
    hog_block_stride: Tuple[int, int] = (1, 1)
    color_hist_bins: Tuple[int, int, int] = (8, 8, 8)
    lbp_radius: int = 1
    lbp_n_points: int = 8
    lbp_grid: Tuple[int, int] = (4, 4)

    def __post_init__(self) -> None:
        if isinstance(self.hog_cell_size, (list, tuple)):
            self.hog_cell_size = (int(self.hog_cell_size[0]), int(self.hog_cell_size[1]))
        if isinstance(self.hog_cells_per_block, (list, tuple)):
            self.hog_cells_per_block = (int(self.hog_cells_per_block[0]), int(self.hog_cells_per_block[1]))
        if isinstance(self.hog_block_stride, (list, tuple)):
            self.hog_block_stride = (int(self.hog_block_stride[0]), int(self.hog_block_stride[1]))
        if isinstance(self.color_hist_bins, (list, tuple)):
            self.color_hist_bins = (int(self.color_hist_bins[0]), int(self.color_hist_bins[1]), int(self.color_hist_bins[2]))
        if isinstance(self.lbp_grid, (list, tuple)):
            self.lbp_grid = (int(self.lbp_grid[0]), int(self.lbp_grid[1]))


# ==============================================================================
# 4. TUNING CANDIDATE GRIDS
# ==============================================================================

@dataclass
class TuningGridConfig:
    """Preconfigured hyperparameter grids for Scikit-Learn validation tuning."""
    linear_svm_grid: Dict[str, List[Any]] = field(
        default_factory=lambda: {"classifier__C": [0.01, 0.05, 0.1, 0.5, 1.0, 5.0]}
    )
    rbf_svm_grid: Dict[str, List[Any]] = field(
        default_factory=lambda: {
            "classifier__C": [1.0, 5.0, 10.0],
            "classifier__gamma": ["scale", 0.01, 0.001],
        }
    )
    rf_grid: Dict[str, List[Any]] = field(
        default_factory=lambda: {
            "classifier__n_estimators": [100, 200, 300],
            "classifier__max_depth": [15, 20, 25, None],
        }
    )

