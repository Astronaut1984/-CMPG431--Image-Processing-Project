"""
================================================================================
PACKAGE: ali.src
================================================================================

Core Modular Engine for Traffic Sign Recognition & Forensic Pipeline.
"""

from ali.src.foundations import (
    BaseFeatureExtractor,
    CanonicalConfig,
    CanonicalNormalizer,
    DiagnosticReport,
    NormalizationMeta,
    RouteTag,
    canonical_normalize,
    safe_read_image,
)

from ali.src.user_config import (
    UserConfig,
)

from ali.src.vision_config import (
    ContrastMethod,
    DenoiseMethod,
    FeatureGeometryConfig,
    FilterConfig,
    IllnessProbesConfig,
    TuningGridConfig,
)

from ali.src.config import (
    AugmentationConfig,
    ClassifierType,
    ControlPanel,
    DatasetConfig,
    FeatureConfig,
    ModelConfig,
    PipelineMode,
    TuningConfig,
)

from ali.src.diagnostics import (
    diagnose_batch,
    diagnose_image,
    probe_blue_mandate,
    probe_compound_clutter,
    probe_noise_sigma,
    probe_photometry,
    probe_specular_glare,
)

from ali.src.preprocessing import (
    apply_bilateral_denoising,
    apply_gamma_lut,
    apply_lab_clahe,
    apply_pitch_black_gamma,
    compute_chromatic_redness,
    create_blue_mask,
    create_dual_red_mask,
    cut_compound_mask,
    cut_compound_valley,
    fuse_glare_fragments,
    fuse_glare_mask,
    preprocess_batch,
    preprocess_image,
)

from ali.src.features import (
    ColorHistExtractor,
    CombinedFeatureExtractor,
    FeatureDiskCache,
    FineScaleHOGExtractor,
    HOGExtractor,
    LBPExtractor,
    ShapeGeometryExtractor,
    SpatialDiscColorExtractor,
    extract_all_cached,
)

from ali.src.models import (
    EvaluationMetrics,
    build_classifier,
    evaluate_model,
    load_model,
    load_model_with_metadata,
    save_model,
)

from ali.src.tuning import (
    TuningCandidate,
    TuningResult,
    apply_tuning_result_to_config,
    get_default_param_grid,
    tune_hyperparameters,
)

from ali.src.tracker import (
    CLASS_NAMES,
    ExperimentTracker,
)

from ali.src.visualization import (
    CANONICAL_TARGET_NAMES,
    plot_confusion_matrix,
    plot_diagnostic_comparison,
    plot_hog_visualization,
    plot_misclassified_gallery,
    plot_per_class_f1,
)

__all__ = [
    # Foundations
    "safe_read_image",
    "CanonicalConfig",
    "NormalizationMeta",
    "canonical_normalize",
    "CanonicalNormalizer",
    "RouteTag",
    "DiagnosticReport",
    "BaseFeatureExtractor",
    # User / Executive Cockpit
    "UserConfig",
    # Vision & Internal Calibration
    "IllnessProbesConfig",
    "FilterConfig",
    "FeatureGeometryConfig",
    "TuningGridConfig",
    "DenoiseMethod",
    "ContrastMethod",
    # Master Config
    "PipelineMode",
    "ClassifierType",
    "FeatureConfig",
    "ModelConfig",
    "TuningConfig",
    "DatasetConfig",
    "ControlPanel",
    # Diagnostics & Probes
    "probe_photometry",
    "probe_noise_sigma",
    "probe_specular_glare",
    "probe_compound_clutter",
    "probe_blue_mandate",
    "diagnose_image",
    "diagnose_batch",
    # Preprocessing & Targeted Cures
    "apply_gamma_lut",
    "apply_lab_clahe",
    "apply_bilateral_denoising",
    "compute_chromatic_redness",
    "create_dual_red_mask",
    "create_blue_mask",
    "fuse_glare_fragments",
    "fuse_glare_mask",
    "cut_compound_valley",
    "cut_compound_mask",
    "preprocess_image",
    "preprocess_batch",
    # Feature Extraction & Smart Disk Cache
    "HOGExtractor",
    "ColorHistExtractor",
    "ShapeGeometryExtractor",
    "LBPExtractor",
    "CombinedFeatureExtractor",
    "FeatureDiskCache",
    "extract_all_cached",
    # Model Factory & Evaluation
    "EvaluationMetrics",
    "build_classifier",
    "evaluate_model",
    "save_model",
    "load_model",
    "load_model_with_metadata",
    # Hyperparameter Tuning Engine
    "TuningCandidate",
    "TuningResult",
    "get_default_param_grid",
    "tune_hyperparameters",
    "apply_tuning_result_to_config",
    # Multi-Split Experiment Tracker
    "ExperimentTracker",
    "CLASS_NAMES",
    # Visualization Suite
    "CANONICAL_TARGET_NAMES",
    "plot_confusion_matrix",
    "plot_per_class_f1",
    "plot_diagnostic_comparison",
    "plot_misclassified_gallery",
    "plot_hog_visualization",
]
