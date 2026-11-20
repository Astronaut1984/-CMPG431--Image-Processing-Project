"""
================================================================================
MODULE: ali.src.user_config
================================================================================

Role & Purpose:
    Simplified Executive User Configuration.
    Exposes strictly the high-level, essential operational knobs that an
    experimenter needs to modify in notebooks or scripts.
    Hides internal low-level computer vision filter sigmas, OpenCV thresholds,
    and kernel sizes (which are safely managed by ali.src.vision_config).

Architectural Flow:
    ┌────────────────────────────────────────────────────────┐
    │                      UserConfig                        │
    │         (The Clean, Executive 8-Knob Cockpit)          │
    │ ├── mode: "adaptive" | "global" | "baseline"           │
    │ ├── model: "linear_svm" | "rbf_svm" | "random_forest"  │
    │ ├── target_size: (48, 48)                              │
    │ ├── split: 1..10  |  fold: 1..5                        │
    │ ├── Features: use_hog, signed_hog, color, shape, lbp   │
    │ └── Safeguards: test_mode (False), enable_tuning(False)│
    └───────────────────────────┬────────────────────────────┘
                                │  .to_control_panel()
                                ▼
    ┌────────────────────────────────────────────────────────┐
    │                      ControlPanel                      │
    │  (Injects User Knobs + Calibrated Vision Constants)    │
    └────────────────────────────────────────────────────────┘

Dependencies:
    - Upstream: None (Stand-alone executive dataclass).
    - Downstream: ali.src.config, ali.notebooks, scripts.
================================================================================
"""

from dataclasses import asdict, dataclass
from typing import Any, Dict, Tuple


VALID_MODES = ("adaptive", "global", "baseline")
VALID_MODELS = ("linear_svm", "rbf_svm", "random_forest", "knn", "voting_ensemble", "xgboost", "catboost", "gpu_ensemble")


@dataclass
class UserConfig:
    """
    Simplified, high-level executive configuration container.

    Attributes:
        mode: Pipeline preprocessing route:
              - "adaptive": Probe optical illness and apply targeted cure (Recommended).
              - "global": Uniform standard daylight filtering applied to all images.
              - "baseline": Pass raw pixels directly to normalizer with zero filtering.
        model: Classifier algorithm:
               - "linear_svm": LinearSVC (balanced weights, C=0.1, fast, top performer).
               - "rbf_svm": Non-linear RBF kernel Support Vector Machine.
               - "random_forest": 200 Decision Trees ensemble (multi-core).
               - "voting_ensemble": Asymmetric soft probability voting (75% SVM + 25% RF).
               - "knn": K-Nearest Neighbors baseline.
        target_size: Canonical canvas size (height, width). Default (48, 48).
        split: Active dataset partition index (1 through 10).
        fold: Active cross-validation fold index (1 through 5).
        use_hog: Extract Histogram of Oriented Gradients (shape & stroke edges).
        signed_hog: True = 18 bins (0-360 deg, 3,528 dims); False = 9 bins (0-180 deg, 1,764 dims).
        use_color: Extract 3D HSV color distribution histogram (512 dims).
        use_shape: Extract circularity, solidity, extent, and Hu moments (8 dims).
        use_lbp: Extract Uniform Local Binary Pattern texture descriptors (944 dims).
        test_mode: Locked to False during development. Touched strictly once
                   at final verification to evaluate against held-out test.csv.
        enable_tuning: Deactivated by default. Set to True only during the final
                       project phase to run hyperparameter grid search on validation.
        enable_augmentation: Toggle for symmetric, train-only data augmentation.
                             Default False.
        use_multiscale_hog: Toggle for additional fine-grain center HOG extraction.
                            Default False.
        use_spatial_disc_color: Toggle for 6-D spatial disc color ratio extraction.
                                Default False.
    """
    mode: str = "adaptive"
    model: str = "linear_svm"
    target_size: Tuple[int, int] = (48, 48)
    split: int = 1
    fold: int = 1
    use_hog: bool = True
    signed_hog: bool = True
    use_color: bool = True
    use_shape: bool = True
    use_lbp: bool = False
    test_mode: bool = False
    enable_tuning: bool = False
    enable_augmentation: bool = False
    use_multiscale_hog: bool = False
    use_spatial_disc_color: bool = False

    def __post_init__(self) -> None:
        self.mode = str(self.mode).lower()
        if self.mode not in VALID_MODES:
            raise ValueError(f"Invalid mode '{self.mode}'. Must be one of {VALID_MODES}.")

        self.model = str(self.model).lower()
        if self.model not in VALID_MODELS:
            raise ValueError(f"Invalid model '{self.model}'. Must be one of {VALID_MODELS}.")

        if isinstance(self.target_size, (list, tuple)):
            self.target_size = (int(self.target_size[0]), int(self.target_size[1]))
            if self.target_size[0] <= 0 or self.target_size[1] <= 0:
                raise ValueError(f"target_size must be positive, got {self.target_size}")
        else:
            raise ValueError(f"target_size must be a tuple or list of 2 ints, got {self.target_size}")

        if not (1 <= int(self.split) <= 10):
            raise ValueError(f"split must be between 1 and 10, got {self.split}")
        if not (1 <= int(self.fold) <= 5):
            raise ValueError(f"fold must be between 1 and 5, got {self.fold}")

    def to_dict(self) -> Dict[str, Any]:
        """Serializes UserConfig to a clean dictionary."""
        d = asdict(self)
        d["target_size"] = list(self.target_size)
        return d

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "UserConfig":
        """Reconstructs UserConfig from a dictionary."""
        filtered = {}
        for k, v in data.items():
            if k in cls.__dataclass_fields__:
                if k == "target_size" and isinstance(v, list):
                    filtered[k] = tuple(v)
                else:
                    filtered[k] = v
        return cls(**filtered)

    def to_control_panel(self) -> Any:
        """
        Convenience factory: automatically converts this simplified UserConfig
        into a full, production-ready ControlPanel with all calibrated CV defaults.
        """
        from ali.src.config import ControlPanel
        return ControlPanel.from_user_config(self)

    def summary_str(self) -> str:
        """Concise one-line summary string for logging in notebooks."""
        return (
            f"[UserConfig] Mode={self.mode} | Model={self.model} | TargetSize={self.target_size} | "
            f"Split={self.split}/10 | Fold={self.fold}/5 | "
            f"HOG={self.use_hog}(signed={self.signed_hog}) | Color={self.use_color} | Shape={self.use_shape} | "
            f"LBP={self.use_lbp} | TestMode={self.test_mode}"
        )
