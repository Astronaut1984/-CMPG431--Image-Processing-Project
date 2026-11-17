"""
================================================================================
UNIT TESTS: ali.tests.test_config
================================================================================

Automated regression suite verifying Centralized Control Panel:
- Default parameters & calibration validity
- Exact mathematical feature dimensionality calculation
- Full bi-directional JSON serialization & round-trip reconstruction
- Deterministic MD5 configuration signatures for smart caching
- Strict parameter bounds validation & type safety
================================================================================
"""

import json
import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ali.src.config import (
    ClassifierType,
    ContrastMethod,
    ControlPanel,
    DatasetConfig,
    DenoiseMethod,
    FeatureConfig,
    FilterConfig,
    IllnessProbesConfig,
    ModelConfig,
    PipelineMode,
    TuningConfig,
    UserConfig,
)
from ali.src.foundations import CanonicalConfig


def test_control_panel_defaults():
    cp = ControlPanel()
    assert cp.mode == PipelineMode.ADAPTIVE
    assert cp.canonical.target_size == (48, 48)
    assert cp.canonical.pad_mode == "reflect"
    assert cp.model.classifier_type == ClassifierType.LINEAR_SVM
    assert cp.model.class_weight == "balanced"
    assert cp.model.svm_c == 0.1
    assert cp.dataset.active_split == 1
    assert cp.dataset.active_fold == 1
    assert cp.dataset.test_mode is False


def test_feature_dimensionality_calculations():
    fc = FeatureConfig()
    # Default: Signed HOG (18 bins) + Color Hist (8x8x8) + Shape (8)
    # HOG: 49 blocks * (2 * 2 * 18) = 3528
    assert fc.compute_hog_dim((48, 48)) == 3528
    assert fc.compute_color_hist_dim() == 512
    assert fc.compute_shape_geometry_dim() == 8
    assert fc.compute_lbp_dim() == 0
    assert fc.expected_total_dim((48, 48)) == 4048

    # Unsigned HOG (9 bins)
    fc_unsigned = FeatureConfig(signed_hog=False)
    assert fc_unsigned.compute_hog_dim((48, 48)) == 1764
    assert fc_unsigned.expected_total_dim((48, 48)) == 2284

    # With LBP enabled
    fc_lbp = FeatureConfig(use_lbp=True)
    assert fc_lbp.compute_lbp_dim() == 59 * 16  # 944
    assert fc_lbp.expected_total_dim((48, 48)) == 4048 + 944


def test_serialization_and_roundtrip():
    cp = ControlPanel()
    # Serialize to dictionary
    d = cp.to_dict()
    assert isinstance(d, dict)
    assert d["mode"] == "adaptive"
    assert d["model"]["classifier_type"] == "linear_svm"
    assert d["canonical"]["target_size"] == [48, 48]

    # Verify pure JSON serializability
    json_str = json.dumps(d)
    assert isinstance(json_str, str)

    # Reconstruct from dict
    cp_restored = ControlPanel.from_dict(d)
    assert cp_restored.mode == PipelineMode.ADAPTIVE
    assert cp_restored.canonical.target_size == (48, 48)
    assert cp_restored.model.classifier_type == ClassifierType.LINEAR_SVM
    assert cp_restored.model.svm_c == 0.1

    # File serialization round-trip
    with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as tmp:
        tmp_path = Path(tmp.name)
    try:
        cp.to_json_file(tmp_path)
        cp_file = ControlPanel.from_json_file(tmp_path)
        assert cp_file.get_signature() == cp.get_signature()
    finally:
        if tmp_path.exists():
            tmp_path.unlink()


def test_deterministic_signatures():
    cp1 = ControlPanel()
    cp2 = ControlPanel()
    # Identical configurations must produce identical signatures
    sig1 = cp1.get_signature()
    sig2 = cp2.get_signature()
    assert sig1 == sig2
    assert len(sig1) == 12

    # Modifying model or features must alter the pipeline signature
    cp3 = ControlPanel(model=ModelConfig(svm_c=0.5))
    assert cp3.get_signature() != sig1

    cp4 = ControlPanel(features=FeatureConfig(signed_hog=False))
    assert cp4.get_signature() != sig1

    # Invariance across dataset splits:
    # Evaluating Split 2 must produce the SAME pipeline signature so all 10 splits group under EXP_XXX_<sig>/
    cp5 = ControlPanel(dataset=DatasetConfig(active_split=2))
    assert cp5.get_pipeline_signature() == sig1
    assert cp5.get_signature() == sig1

    # But full signature reflects the exact split
    assert cp5.get_full_signature() != cp1.get_full_signature()


def test_parameter_validation_guards():
    # Invalid split
    try:
        DatasetConfig(active_split=0)
        assert False, "Should raise ValueError for active_split < 1"
    except ValueError:
        pass

    try:
        DatasetConfig(active_split=11)
        assert False, "Should raise ValueError for active_split > 10"
    except ValueError:
        pass

    # Invalid fold
    try:
        DatasetConfig(active_fold=6)
        assert False, "Should raise ValueError for active_fold > 5"
    except ValueError:
        pass

    # Invalid threshold
    try:
        IllnessProbesConfig(dark_ratio_thresh=1.2)
        assert False, "Should raise ValueError for dark_ratio_thresh > 1.0"
    except ValueError:
        pass

    # Invalid SVM C
    try:
        ModelConfig(svm_c=-1.0)
        assert False, "Should raise ValueError for negative svm_c"
    except ValueError:
        pass


def test_summary_string_display():
    cp = ControlPanel()
    summary = cp.summary_str()
    assert "CONTROL PANEL MASTER CONFIG" in summary
    assert "Signature:" in summary
    assert "Total Feature Dim: 4048" in summary
    assert "linear_svm (balanced)" in summary


def test_user_config():
    # Test default simplified UserConfig
    uc = UserConfig()
    assert uc.mode == "adaptive"
    assert uc.model == "linear_svm"
    assert uc.target_size == (48, 48)
    assert uc.split == 1
    assert uc.fold == 1
    assert uc.use_hog is True
    assert uc.signed_hog is True
    assert uc.use_color is True
    assert uc.use_shape is True
    assert uc.use_lbp is False
    assert uc.test_mode is False
    assert uc.enable_tuning is False

    # Convert to full ControlPanel
    cp = uc.to_control_panel()
    assert cp.mode == PipelineMode.ADAPTIVE
    assert cp.model.classifier_type == ClassifierType.LINEAR_SVM
    assert cp.dataset.active_split == 1
    assert cp.features.use_hog is True
    assert cp.features.signed_hog is True
    assert cp.canonical.target_size == (48, 48)  # Calibrated vision default injected

    # Test reverse conversion: ControlPanel -> UserConfig
    uc_reversed = cp.to_user_config()
    assert uc_reversed.mode == "adaptive"
    assert uc_reversed.model == "linear_svm"
    assert uc_reversed.target_size == (48, 48)
    assert uc_reversed.split == 1

    # Test custom UserConfig with custom target_size
    custom_uc = UserConfig(
        model="rbf_svm",
        target_size=(64, 64),
        split=3,
        fold=2,
        signed_hog=False,
        use_lbp=True
    )
    custom_cp = ControlPanel.from_user_config(custom_uc)
    assert custom_cp.model.classifier_type == ClassifierType.RBF_SVM
    assert custom_cp.canonical.target_size == (64, 64)
    assert custom_cp.dataset.active_split == 3
    assert custom_cp.dataset.active_fold == 2
    assert custom_cp.features.signed_hog is False
    assert custom_cp.features.use_lbp is True

    # Test serialization round-trip
    uc_dict = custom_uc.to_dict()
    assert uc_dict["model"] == "rbf_svm"
    assert uc_dict["target_size"] == [64, 64]
    restored_uc = UserConfig.from_dict(uc_dict)
    assert restored_uc.model == "rbf_svm"
    assert restored_uc.target_size == (64, 64)
    assert restored_uc.split == 3

    # Test summary string
    s = custom_uc.summary_str()
    assert "[UserConfig]" in s
    assert "rbf_svm" in s
    assert "(64, 64)" in s

    # Test ModelConfig speed/parallelism defaults
    mc = ModelConfig()
    assert mc.n_jobs == -1
    assert mc.svm_dual is False

    # Test validation
    try:
        UserConfig(mode="invalid_mode")
        assert False, "Should raise ValueError for invalid mode"
    except ValueError:
        pass

    try:
        UserConfig(model="invalid_model")
        assert False, "Should raise ValueError for invalid model"
    except ValueError:
        pass

    try:
        UserConfig(split=15)
        assert False, "Should raise ValueError for split > 10"
    except ValueError:
        pass


if __name__ == "__main__":
    test_control_panel_defaults()
    test_feature_dimensionality_calculations()
    test_serialization_and_roundtrip()
    test_deterministic_signatures()
    test_parameter_validation_guards()
    test_summary_string_display()
    test_user_config()
    print("All ControlPanel & UserConfig unit tests passed successfully!")


