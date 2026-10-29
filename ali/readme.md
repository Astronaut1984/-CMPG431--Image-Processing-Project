# Traffic Sign Recognition — Ali's Module

This directory contains research, exploratory data analysis, feature engineering pipelines, and evaluation benchmarks for the Traffic Sign Recognition project.

## Directory Layout
- **`models/`**: Saved trained model artifacts (`.joblib` / `.pkl`).
- **`results/`**: Auto-incremented experiment logs and predictions (`result_1/`, `result_2/`, etc.).
- **`splits/`**: Fixed stratified train/validation index files (`train_split.csv`, `val_split.csv`).
- **`src/`**: Modular pipeline components (`preprocess.py`, `segment.py`, `features.py`, `models.py`).
- **`rules_and_approach.md`**: Technical specifications, boundaries, pipeline architecture, and task ledger.
- **`traffic_sign_forensic_eda.ipynb`**: Forensic exploratory data analysis across the 6,960 dataset images.
- **`run_pipeline.py`**: Standard automated pipeline runner with auto-incrementing results and evaluation.

## Running the Pipeline
Run with zero arguments to test all images in `data_set/` and auto-save to the next `result_N`:
```bash
python ali/run_pipeline.py
```
Or run on a specific folder:
```bash
python ali/run_pipeline.py --input-dir data_set/2
```

## Core Guidelines
- **Scope:** All code, outputs, and artifacts are strictly isolated within `ali/`. Outside directories are read-only.
- **Environment:** Run using the `imageprocessing` environment. Package changes require prior approval.
- **Naming Convention:** All directories and files must be lowercase with underscores (`_`) only.
- **Version Control:** Git commits and pushes are executed manually and explicitly.
- **Standards:** All modules are written with clean, modular interfaces and documented with quantitative validation results.
