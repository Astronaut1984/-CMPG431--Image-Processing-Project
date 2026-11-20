"""
================================================================================
UNIT TESTS: ali.tests.test_predict
================================================================================

Automated regression suite verifying Official Autograder Entrypoint (ali/predict.py):
- Full CLI execution: python ali/predict.py --input-dir <dir> --output-csv <out.csv>
- Strict compliance with two-column autograder schema: 'file_name,class'
- POSIX LF ('\\n') line endings verification
- Self-adaptation of feature configuration from model metadata
- Filtering of hidden OS artifact files (e.g. ._0001.png)
- Corrupted file / non-image fallback to majority class '1'
- Empty input directory handling
================================================================================
"""

import csv
import subprocess
import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import cv2
import numpy as np

from ali.predict import configure_pipeline_from_model_metadata, run_inference
from ali.src.config import ControlPanel


def test_metadata_self_adaptation():
    """Verifies that predict automatically adapts its feature extraction to model metadata."""
    class DummyModel:
        metadata_ = {
            "features": {
                "signed_hog": False,
                "use_lbp": True,
            },
            "canonical": {
                "target_size": [32, 32],
                "pad_mode": "constant",
            }
        }

    cp = configure_pipeline_from_model_metadata(DummyModel())
    assert cp.features.signed_hog is False
    assert cp.features.use_lbp is True
    assert cp.canonical.target_size == (32, 32)
    assert cp.canonical.pad_mode == "constant"


def test_predict_on_synthetic_images(tmp_path: Path):
    """Verifies that predict generates valid predictions and filters hidden files."""
    input_dir = tmp_path / "test_images"
    input_dir.mkdir(parents=True, exist_ok=True)
    out_csv = tmp_path / "predictions.csv"

    # Image 0: Red circle
    img0 = np.zeros((40, 40, 3), dtype=np.uint8)
    cv2.circle(img0, (20, 20), 16, (0, 0, 255), 3)
    cv2.imwrite(str(input_dir / "sign_000.png"), img0)

    # Image 1: Blue circle
    img1 = np.zeros((44, 44, 3), dtype=np.uint8)
    cv2.circle(img1, (22, 22), 18, (255, 0, 0), -1)
    cv2.imwrite(str(input_dir / "sign_001.png"), img1)

    # Image 2: Corrupted non-image file
    corrupt_file = input_dir / "sign_002_corrupt.png"
    with open(corrupt_file, "w") as f:
        f.write("Not a valid image file")

    # Image 3: Hidden OS artifact file (MUST BE FILTERED OUT)
    hidden_file = input_dir / "._sign_hidden.png"
    with open(hidden_file, "w") as f:
        f.write("AppleDouble artifact")

    # Run inference
    model_path = REPO_ROOT / "ali" / "models" / "model.joblib"
    count = run_inference(
        input_dir=input_dir,
        output_csv=out_csv,
        model_path=model_path if model_path.exists() else None
    )

    # Hidden file must be skipped: count should be exactly 3
    assert count == 3
    assert out_csv.exists()

    # Verify POSIX LF line endings in raw bytes
    raw_bytes = out_csv.read_bytes()
    assert b"\r\n" not in raw_bytes
    assert b"\n" in raw_bytes

    # Verify CSV schema
    rows = []
    with open(out_csv, "r", newline="", encoding="utf-8") as f:
        reader = csv.reader(f)
        header = next(reader)
        assert header == ["file_name", "class"]
        for r in reader:
            rows.append(r)

    assert len(rows) == 3
    names = [r[0] for r in rows]
    labels = [r[1] for r in rows]

    assert "sign_000.png" in names
    assert "sign_001.png" in names
    assert "sign_002_corrupt.png" in names
    assert "._sign_hidden.png" not in names  # Confirmed hidden file was skipped

    # Corrupted image must fall back to '1'
    corrupt_idx = names.index("sign_002_corrupt.png")
    assert labels[corrupt_idx] == "1"

    # All labels must be in {'0', '1', '2', '3', '4'}
    for lbl in labels:
        assert lbl in {"0", "1", "2", "3", "4"}


def test_predict_empty_directory(tmp_path: Path):
    """Verifies that an empty input directory yields a valid header-only CSV."""
    empty_dir = tmp_path / "empty_dir"
    empty_dir.mkdir(parents=True, exist_ok=True)
    out_csv = tmp_path / "empty_preds.csv"

    count = run_inference(input_dir=empty_dir, output_csv=out_csv)
    assert count == 0
    assert out_csv.exists()

    with open(out_csv, "r", newline="", encoding="utf-8") as f:
        reader = list(csv.reader(f))
        assert len(reader) == 1
        assert reader[0] == ["file_name", "class"]


def test_predict_cli_invocation(tmp_path: Path):
    """Verifies executing ali/predict.py via subprocess CLI contract."""
    input_dir = tmp_path / "cli_input"
    input_dir.mkdir(parents=True, exist_ok=True)
    out_csv = tmp_path / "cli_output.csv"

    # Create dummy image
    img = np.full((32, 32, 3), 128, dtype=np.uint8)
    cv2.imwrite(str(input_dir / "test_frame_01.png"), img)

    cmd = [
        sys.executable,
        str(REPO_ROOT / "ali" / "predict.py"),
        "--input-dir", str(input_dir),
        "--output-csv", str(out_csv)
    ]

    res = subprocess.run(cmd, capture_output=True, text=True)
    assert res.returncode == 0, f"CLI failed: {res.stderr}"
    assert out_csv.exists()

    with open(out_csv, "r", newline="", encoding="utf-8") as f:
        reader = list(csv.reader(f))
        assert len(reader) == 2
        assert reader[0] == ["file_name", "class"]
        assert reader[1][0] == "test_frame_01.png"
        assert reader[1][1] in {"0", "1", "2", "3", "4"}


if __name__ == "__main__":
    test_metadata_self_adaptation()

    with tempfile.TemporaryDirectory() as td:
        p = Path(td)
        test_predict_on_synthetic_images(p)
        test_predict_empty_directory(p)
        test_predict_cli_invocation(p)

    print("All Official Autograder Entrypoint unit tests passed successfully!")
