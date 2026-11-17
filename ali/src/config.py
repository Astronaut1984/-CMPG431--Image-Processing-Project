"""
================================================================================
MODULE: ali.src.config
================================================================================

Role & Purpose:
    Centralized Control Panel and Master Orchestration Hub.
    Bridges high-level executive knobs (from ali.src.user_config) with
    calibrated computer vision constants (from ali.src.vision_config).
    Serves as the Single Source of Truth for the entire recognition pipeline.

Architectural Flow & System Boundaries:
    ┌────────────────────────────────────────────────────────┐
    │              ali.src.user_config (Tier 1)              │
    │         (Simplified Executive Knobs: 8 Switches)       │
    └───────────────────────────┬────────────────────────────┘
                                │  .to_control_panel()
                                ▼
    ┌────────────────────────────────────────────────────────┐
    │             ali.src.vision_config (Tier 2)             │
    │        (Calibrated EDA Constants, Filters, Grids)      │
    └───────────────────────────┬────────────────────────────┘
                                │
                                ▼
    ┌────────────────────────────────────────────────────────┐
    │               ali.src.config.ControlPanel              │
    │  - Invariant Pipeline Signatures across all 10 Splits  │
    │  - Bi-directional JSON & UserConfig Serialization      │
    │  - Theoretical Feature Dimensionality Verification     │
    │  - Multi-Core CPU Parallelism & Primal SVM Solvers     │
    └────────────────────────────────────────────────────────┘

Dependencies:
    - Upstream: ali.src.foundations (CanonicalConfig, RouteTag),
                ali.src.user_config (UserConfig),
                ali.src.vision_config (IllnessProbesConfig, FilterConfig, etc.)
    - Downstream: ali.src.diagnostics, ali.src.preprocessing, ali.src.features,
                  ali.src.models, ali.src.tuning, ali.src.tracker,
                  ali.src.visualization, ali.predict, notebooks.
================================================================================
"""

import hashlib
import json
from dataclasses import asdict, dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

from ali.src.augmentation import AugmentationConfig
from ali.src.foundations import CanonicalConfig, RouteTag
from ali.src.user_config import UserConfig
from ali.src.vision_config import (
    ContrastMethod,
    DenoiseMethod,
    FeatureGeometryConfig,
    FilterConfig,
    IllnessProbesConfig,
    TuningGridConfig,
)


# ==============================================================================
# 1. ENUMERATIONS & STRONGLY-TYPED METHOD SELECTORS
# ==============================================================================

class PipelineMode(str, Enum):
    """
    Operational execution mode for image preprocessing.

    Values:
        ADAPTIVE: Optical probe inspects incoming image; applies targeted cure
                  strictly to diagnosed illnesses (shadow, noise, glare, clutter).
        GLOBAL:   Uniform standard enhancement applied unconditionally to all images.
        BASELINE: Raw optical pixels passed directly to canvas normalizer without filtering.
    """
    ADAPTIVE = "adaptive"
    GLOBAL = "global"
    BASELINE = "baseline"


class ClassifierType(str, Enum):
    """
    Machine learning classifier architecture.

    Values:
        LINEAR_SVM:      Linear Support Vector Classifier (calibrated C=0.1, fast, top performer).
        RBF_SVM:         Radial Basis Function Kernel SVM (non-linear decision boundaries).
        RANDOM_FOREST:   Ensemble of decision trees (200 trees, multi-core parallel).
        KNN:             K-Nearest Neighbors.
        VOTING_ENSEMBLE: Soft Probability Voting ensemble (asymmetric weights favoring SVM).
    """
    LINEAR_SVM = "linear_svm"
    RBF_SVM = "rbf_svm"
    RANDOM_FOREST = "random_forest"
    KNN = "knn"
    VOTING_ENSEMBLE = "voting_ensemble"
    XGBOOST = "xgboost"
    CATBOOST = "catboost"
    GPU_ENSEMBLE = "gpu_ensemble"


# ==============================================================================
# 2. SUB-CONFIGURATION SPECIFICATIONS
# ==============================================================================

@dataclass
class FeatureConfig:
    """
    Configuration and toggles for multi-modal feature extraction suite.

    Mathematical Dimensionality Contract (on 48x48 canvas):
        - HOG:
          * Cell size (6, 6) -> 8 x 8 = 64 cells.
          * Block size (2, 2) cells with stride (1, 1) -> 7 x 7 = 49 blocks.
          * Signed HOG (18 bins, 0-360 deg): 49 blocks * (2*2*18) = 3,528 dimensions.
          * Unsigned HOG (9 bins, 0-180 deg): 49 blocks * (2*2*9)  = 1,764 dimensions.
        - Color Histogram:
          * 3D HSV histogram with (8, 8, 8) bins -> 512 dimensions.
        - Shape Geometry:
          * Circularity, extent, solidity, aspect ratio, polygon vertices,
            and log-Hu moments -> 8 dimensions.
        - LBP Texture (Optional):
          * 59-pattern Uniform LBP across 4x4 spatial cells -> 944 dimensions.
    """
    use_hog: bool = True
    signed_hog: bool = True
    hog_cell_size: Tuple[int, int] = (6, 6)
    hog_cells_per_block: Tuple[int, int] = (2, 2)
    hog_block_stride: Tuple[int, int] = (1, 1)

    use_color_hist: bool = True
    color_hist_bins: Tuple[int, int, int] = (8, 8, 8)

    use_shape_geometry: bool = True

    use_lbp: bool = False
    lbp_radius: int = 1
    lbp_n_points: int = 8
    lbp_grid: Tuple[int, int] = (4, 4)

    use_multiscale_hog: bool = False
    multiscale_cell_size: Tuple[int, int] = (4, 4)

    # Spatial Disc & Annular Ring Color Ratio (6 Dimensions)
    use_spatial_disc_color: bool = False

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

    def compute_hog_dim(self, canvas_size: Tuple[int, int] = (48, 48)) -> int:
        """Calculates exact theoretical HOG dimensions given canvas and cell parameters."""
        if not self.use_hog:
            return 0
        h, w = canvas_size
        ch, cw = self.hog_cell_size
        n_cells_y = h // ch
        n_cells_x = w // cw
        b_cells_y, b_cells_x = self.hog_cells_per_block
        s_cells_y, s_cells_x = self.hog_block_stride

        n_blocks_y = (n_cells_y - b_cells_y) // s_cells_y + 1
        n_blocks_x = (n_cells_x - b_cells_x) // s_cells_x + 1
        bins = 18 if self.signed_hog else 9
        return n_blocks_y * n_blocks_x * b_cells_y * b_cells_x * bins

    def compute_color_hist_dim(self) -> int:
        """Calculates color histogram dimensions."""
        if not self.use_color_hist:
            return 0
        return self.color_hist_bins[0] * self.color_hist_bins[1] * self.color_hist_bins[2]

    def compute_shape_geometry_dim(self) -> int:
        """Calculates geometric shape descriptor dimensions."""
        return 8 if self.use_shape_geometry else 0

    def compute_lbp_dim(self) -> int:
        """Calculates uniform LBP texture descriptor dimensions."""
        if not self.use_lbp:
            return 0
        # 59 uniform patterns (58 uniform + 1 non-uniform) per grid cell
        return 59 * self.lbp_grid[0] * self.lbp_grid[1]

    def compute_multiscale_hog_dim(self) -> int:
        """Calculates fine-grain central HOG dimensions if multiscale is enabled."""
        if not getattr(self, "use_multiscale_hog", False):
            return 0
        # Fine-grain HOG on 32x32 center crop: cell (4,4), block (2,2), stride (1,1), 9 bins
        # (8-2+1) * (8-2+1) * 2 * 2 * 9 = 49 * 36 = 1,764 dimensions
        return 1764

    def compute_spatial_disc_color_dim(self) -> int:
        """Calculates spatial disc & annular ring color descriptor dimensions."""
        if not getattr(self, "use_spatial_disc_color", False):
            return 0
        return 6

    def expected_total_dim(self, canvas_size: Tuple[int, int] = (48, 48)) -> int:
        """Returns exact total concatenated feature dimensionality."""
        return (
            self.compute_hog_dim(canvas_size)
            + self.compute_multiscale_hog_dim()
            + self.compute_color_hist_dim()
            + self.compute_shape_geometry_dim()
            + self.compute_lbp_dim()
            + self.compute_spatial_disc_color_dim()
        )


@dataclass
class ModelConfig:
    """
    Configuration specification for Scikit-Learn classifier pipelines.

    Calibrated Defaults & Defenses:
        - classifier_type: Linear Support Vector Classifier (calibrated C=0.1).
        - class_weight='balanced': Strictly enforced to protect minority Class 0 (only 210 frames).
        - svm_dual=False: Solves primal optimization problem (faster & numerically stable for N > D).
        - n_jobs=-1: Multi-core parallel execution for Random Forest (10x faster training).
        - use_pca: Optional toggleable dimensionality reduction (retaining 95% variance).
        - voting_weights: Asymmetric soft voting weights (0.75 SVM, 0.25 RF) preventing
          weaker models from democratically outvoting the high-precision SVM.
    """
    classifier_type: ClassifierType = ClassifierType.LINEAR_SVM
    class_weight: str = "balanced"
    random_state: int = 42

    use_pca: bool = False
    pca_n_components: float = 0.95

    # Linear SVM Hyperparameters (calibrated default: C=0.1, primal solver for N > D)
    svm_c: float = 0.1
    svm_max_iter: int = 3000
    svm_dual: bool = False

    # RBF SVM Hyperparameters
    rbf_c: float = 5.0
    rbf_gamma: str = "scale"

    # Random Forest Hyperparameters (n_jobs=-1 utilizes all CPU cores)
    rf_n_estimators: int = 200
    rf_max_depth: Optional[int] = 20
    n_jobs: int = -1

    # Voting Ensemble Hyperparameters (asymmetric weights favoring SVM)
    voting_weights: Tuple[float, float] = (0.75, 0.25)

    # CatBoost Hyperparameters (Tuned GPU Gradient Boosting)
    cb_iterations: int = 600
    cb_depth: int = 6
    cb_learning_rate: float = 0.05
    cb_l2_leaf_reg: float = 3.0

    def __post_init__(self) -> None:
        if isinstance(self.classifier_type, str):
            self.classifier_type = ClassifierType(self.classifier_type)
        if isinstance(self.voting_weights, (list, tuple)):
            self.voting_weights = (float(self.voting_weights[0]), float(self.voting_weights[1]))
        if self.svm_c <= 0:
            raise ValueError(f"svm_c must be positive, got {self.svm_c}")


@dataclass
class TuningConfig:
    """
    Configuration for hyperparameter grid search executed strictly on validation folds.

    Role & Rationale:
        Tuning is deactivated by default during development. Reserved strictly for
        the final project phase to squeeze out marginal decimal gains on fold validation.
        Grid search strictly scores Macro F1 to protect minority Class 0.
    """
    enabled: bool = False
    scoring_metric: str = "f1_macro"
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


@dataclass
class DatasetConfig:
    """
    Data routing, split index selection, and validation fold targeting.

    Attributes:
        data_root: Root directory of raw image classes ('data_set').
        splits_root: Root directory of leak-free stratified splits ('ali/splits').
        active_split: Selected split version index (1 through 10).
        active_fold: Selected validation fold index (1 through 5).
        test_mode: Locked to False during development. Touched strictly once
                   at final verification to evaluate held-out test.csv.
    """
    data_root: str = "data_set"
    splits_root: str = "ali/splits"
    active_split: int = 1
    active_fold: int = 1
    test_mode: bool = False

    def __post_init__(self) -> None:
        if not (1 <= self.active_split <= 10):
            raise ValueError(f"active_split must be between 1 and 10, got {self.active_split}")
        if not (1 <= self.active_fold <= 5):
            raise ValueError(f"active_fold must be between 1 and 5, got {self.active_fold}")


# ==============================================================================
# 3. MASTER CONTROL PANEL
# ==============================================================================

@dataclass
class ControlPanel:
    """
    Master centralized control panel orchestrating the entire system.

    Role & Rationale:
        Encapsulates all system settings in a single strongly-typed container.
        Provides deterministic pipeline signatures invariant across splits,
        bi-directional conversion to UserConfig, JSON serialization, and display summaries.
    """
    mode: PipelineMode = PipelineMode.ADAPTIVE
    canonical: CanonicalConfig = field(default_factory=CanonicalConfig)
    probes: IllnessProbesConfig = field(default_factory=IllnessProbesConfig)
    filters: FilterConfig = field(default_factory=FilterConfig)
    features: FeatureConfig = field(default_factory=FeatureConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    tuning: TuningConfig = field(default_factory=TuningConfig)
    dataset: DatasetConfig = field(default_factory=DatasetConfig)
    augmentation: AugmentationConfig = field(default_factory=AugmentationConfig)

    def __post_init__(self) -> None:
        if isinstance(self.mode, str):
            self.mode = PipelineMode(self.mode)
        if isinstance(self.canonical, dict):
            self.canonical = CanonicalConfig(**self.canonical)
        if isinstance(self.probes, dict):
            self.probes = IllnessProbesConfig(**self.probes)
        if isinstance(self.filters, dict):
            self.filters = FilterConfig(**self.filters)
        if isinstance(self.features, dict):
            self.features = FeatureConfig(**self.features)
        if isinstance(self.model, dict):
            self.model = ModelConfig(**self.model)
        if isinstance(self.tuning, dict):
            self.tuning = TuningConfig(**self.tuning)
        if isinstance(self.dataset, dict):
            self.dataset = DatasetConfig(**self.dataset)
        if isinstance(self.augmentation, dict):
            self.augmentation = AugmentationConfig(**self.augmentation)

    @classmethod
    def from_user_config(cls, user_config: UserConfig) -> "ControlPanel":
        """
        Constructs a complete production ControlPanel from a simplified UserConfig.

        Injects all calibrated vision defaults while applying the user's high-level switches.
        """
        mode = PipelineMode(user_config.mode)
        canonical = CanonicalConfig(target_size=user_config.target_size)
        features = FeatureConfig(
            use_hog=user_config.use_hog,
            signed_hog=user_config.signed_hog,
            use_color_hist=user_config.use_color,
            use_shape_geometry=user_config.use_shape,
            use_lbp=user_config.use_lbp,
            use_multiscale_hog=getattr(user_config, "use_multiscale_hog", False),
            use_spatial_disc_color=getattr(user_config, "use_spatial_disc_color", False)
        )
        model = ModelConfig(
            classifier_type=ClassifierType(user_config.model),
            class_weight="balanced"
        )
        dataset = DatasetConfig(
            active_split=user_config.split,
            active_fold=user_config.fold,
            test_mode=user_config.test_mode
        )
        tuning = TuningConfig(
            enabled=user_config.enable_tuning,
            scoring_metric="f1_macro"
        )
        augmentation = AugmentationConfig(
            enabled=getattr(user_config, "enable_augmentation", False)
        )
        return cls(
            mode=mode,
            canonical=canonical,
            features=features,
            model=model,
            dataset=dataset,
            tuning=tuning,
            augmentation=augmentation
        )

    def to_user_config(self) -> UserConfig:
        """
        Extracts a clean, simplified UserConfig from this master ControlPanel.

        Provides complete two-way symmetry between executive and internal tiers.
        """
        return UserConfig(
            mode=self.mode.value,
            model=self.model.classifier_type.value,
            target_size=self.canonical.target_size,
            split=self.dataset.active_split,
            fold=self.dataset.active_fold,
            use_hog=self.features.use_hog,
            signed_hog=self.features.signed_hog,
            use_color=self.features.use_color_hist,
            use_shape=self.features.use_shape_geometry,
            use_lbp=self.features.use_lbp,
            test_mode=self.dataset.test_mode,
            enable_tuning=self.tuning.enabled,
            enable_augmentation=self.augmentation.enabled,
            use_multiscale_hog=getattr(self.features, "use_multiscale_hog", False),
            use_spatial_disc_color=getattr(self.features, "use_spatial_disc_color", False)
        )

    def to_dict(self) -> Dict[str, Any]:
        """Recursively serializes entire ControlPanel to a pure JSON-serializable dict."""
        def _serialize(obj: Any) -> Any:
            if isinstance(obj, Enum):
                return obj.value
            elif isinstance(obj, (list, tuple)):
                return [_serialize(x) for x in obj]
            elif isinstance(obj, dict):
                return {k: _serialize(v) for k, v in obj.items()}
            elif hasattr(obj, "__dataclass_fields__"):
                return {k: _serialize(getattr(obj, k)) for k in obj.__dataclass_fields__}
            return obj

        return _serialize(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ControlPanel":
        """Recursively reconstructs ControlPanel from a serialized dictionary."""
        data_copy = dict(data)
        mode = PipelineMode(data_copy.get("mode", "adaptive"))

        canonical_data = data_copy.get("canonical", {})
        canonical = CanonicalConfig.from_dict(canonical_data) if canonical_data else CanonicalConfig()

        probes_data = data_copy.get("probes", {})
        probes = IllnessProbesConfig(**probes_data) if probes_data else IllnessProbesConfig()

        filters_data = data_copy.get("filters", {})
        filters = FilterConfig(**filters_data) if filters_data else FilterConfig()

        features_data = data_copy.get("features", {})
        features = FeatureConfig(**features_data) if features_data else FeatureConfig()

        model_data = data_copy.get("model", {})
        model = ModelConfig(**model_data) if model_data else ModelConfig()

        tuning_data = data_copy.get("tuning", {})
        tuning = TuningConfig(**tuning_data) if tuning_data else TuningConfig()

        dataset_data = data_copy.get("dataset", {})
        dataset = DatasetConfig(**dataset_data) if dataset_data else DatasetConfig()

        aug_data = data_copy.get("augmentation", {})
        augmentation = AugmentationConfig(**aug_data) if aug_data else AugmentationConfig()

        return cls(
            mode=mode,
            canonical=canonical,
            probes=probes,
            filters=filters,
            features=features,
            model=model,
            tuning=tuning,
            dataset=dataset,
            augmentation=augmentation
        )

    def to_json_file(self, path: Union[str, Path]) -> None:
        """Saves configuration to a formatted JSON file."""
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        with open(p, "w") as f:
            json.dump(self.to_dict(), f, indent=2)

    @classmethod
    def from_json_file(cls, path: Union[str, Path]) -> "ControlPanel":
        """Loads configuration from a JSON file."""
        p = Path(path)
        with open(p, "r") as f:
            data = json.load(f)
        return cls.from_dict(data)

    @property
    def classifier_type(self) -> ClassifierType:
        """Convenience property for model classifier type."""
        return self.model.classifier_type

    @property
    def target_size(self) -> Tuple[int, int]:
        """Convenience property for canonical target size."""
        return self.canonical.target_size

    @property
    def enable_augmentation(self) -> bool:
        """Convenience property for data augmentation switch."""
        return self.augmentation.enabled

    @enable_augmentation.setter
    def enable_augmentation(self, value: bool) -> None:
        self.augmentation.enabled = bool(value)

    @property
    def use_multiscale_hog(self) -> bool:
        """Convenience property for multiscale HOG feature switch."""
        return getattr(self.features, "use_multiscale_hog", False)

    @use_multiscale_hog.setter
    def use_multiscale_hog(self, value: bool) -> None:
        self.features.use_multiscale_hog = bool(value)

    @property
    def use_spatial_disc_color(self) -> bool:
        """Convenience property for spatial disc color feature switch."""
        return getattr(self.features, "use_spatial_disc_color", False)

    @use_spatial_disc_color.setter
    def use_spatial_disc_color(self, value: bool) -> None:
        self.features.use_spatial_disc_color = bool(value)

    def get_pipeline_signature(self) -> str:
        """
        Computes a deterministic MD5 signature of the PIPELINE ARCHITECTURE ONLY.

        Invariant across splits and folds:
            Hashes strictly: mode, canonical, probes, filters, features, model, augmentation.
            Excludes: active_split and active_fold.

        Role & Rationale:
            Allows ali.src.tracker to group all 10 split runs under the SAME
            EXP_XXX_<signature>/ folder so it can compute aggregate Mean ± Std.
        """
        d = self.to_dict()
        pipeline_dict = {
            "mode": d.get("mode"),
            "canonical": d.get("canonical"),
            "probes": d.get("probes"),
            "filters": d.get("filters"),
            "features": d.get("features"),
            "model": d.get("model"),
            "augmentation": d.get("augmentation") if getattr(self.augmentation, "enabled", False) else None,
        }
        serialized_str = json.dumps(pipeline_dict, sort_keys=True)
        return hashlib.md5(serialized_str.encode("utf-8")).hexdigest()[:12]

    def get_full_signature(self) -> str:
        """Computes deterministic MD5 signature of the entire configuration including split & fold."""
        serialized_str = json.dumps(self.to_dict(), sort_keys=True)
        return hashlib.md5(serialized_str.encode("utf-8")).hexdigest()[:12]

    def get_signature(self) -> str:
        """Default signature aliases get_pipeline_signature() for experiment grouping."""
        return self.get_pipeline_signature()

    def summary_str(self) -> str:
        """Returns a multi-line formatted executive summary of the active configuration."""
        total_dim = self.features.expected_total_dim(self.canonical.target_size)
        return (
            f"╔════════════════════════════════════════════════════════════════════════╗\n"
            f"║                      CONTROL PANEL MASTER CONFIG                       ║\n"
            f"╠════════════════════════════════════════════════════════════════════════╣\n"
            f"║  Signature:        {self.get_signature():<52}║\n"
            f"║  Pipeline Mode:    {self.mode.value:<52}║\n"
            f"║  Target Canvas:    {str(self.canonical.target_size) + ' (' + self.canonical.pad_mode + ')':<52}║\n"
            f"║  Classifier:       {self.model.classifier_type.value + ' (balanced)':<52}║\n"
            f"║  Features:         HOG={str(self.features.use_hog)+' (signed='+str(self.features.signed_hog)+')'} | Color={str(self.features.use_color_hist)} | Shape={str(self.features.use_shape_geometry)} | LBP={str(self.features.use_lbp):<9}║\n"
            f"║  Total Feature Dim: {total_dim:<51}║\n"
            f"║  Augmentation:     Enabled={str(self.augmentation.enabled):<10} | Copies={self.augmentation.copies_per_image:<5} | MultiScale={str(getattr(self.features, 'use_multiscale_hog', False)):<14}║\n"
            f"║  Active Dataset:   Split {self.dataset.active_split}/10 | Fold {self.dataset.active_fold}/5 | TestMode={str(self.dataset.test_mode):<18}║\n"
            f"║  Tuning (Val):     Enabled={str(self.tuning.enabled):<52}║\n"
            f"╚════════════════════════════════════════════════════════════════════════╝"
        )
