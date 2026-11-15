# Agent Rules — Project Structure & File Guide

## Project Overview

**Traffic Sign Recognition** using Classical Image Processing & Classical Machine Learning (CPU-only, Python 3.13).
Five classes: 0 Speed Limit 20, 1 Speed Limit 30, 2 No Heavy Trucks, 3 Priority at Intersection, 4 Go Straight.
Graded by **weighted F1** on a hidden test set, ranked against other teams. No deep learning or pretrained networks.

---

## Directory Structure Tree & File Explanations

> _Note: `Training_Set` (training images), `venv` (virtual environment) and `.cache` (generated) are not described in detail._

```
Project_George/
│
├── agent_rules.md            # This file. Guides AI agents on architecture, file purposes and rules.
│
├── predict.py                # Autograder entry point. Reads --input-dir (.png only), imports
│                             # src.features, loads model/model.joblib, writes predictions.csv.
│                             # Never trains or splits. Always writes a valid CSV (fallback label).
│
├── _model.py                 # Mock model (MemoryModel) for early pipeline testing only.
│                             # Not used by the real pipeline; ignore or delete.
│
├── requirements.txt          # Dependencies installed by the autograder. Must cover every src/ import.
├── req.txt                   # Supplementary requirements file.
├── .gitignore                # Ignore .cache/, venv/, Training_Set/. Do NOT ignore model/ or split.csv.
├── split.csv                 # Committed train/holdout manifest (path,label,split). Created once.
│
├── src/                      # Reusable code shared by training, evaluation and prediction.
│   ├── __init__.py           # Makes src a package (required for `from src.x import ...`).
│   ├── config.py             # Paths, SEED, N_SPLITS, IMG_SIZE, HOLDOUT_FRAC, CLASS_NAMES.
│   ├── data.py               # scan_dataset(), load_dataset(split="train"|"holdout"|"all"),
│   │                         # get_groups() (optional group-aware CV).
│   ├── features.py           # preprocess(), extract_features(), cached extract_all().
│   │                         # Shared by train and predict. Per-image only; nothing is fitted here.
│   ├── model.py              # build_pipeline(): scaler, PCA, classifier (all fitted components).
│   ├── evaluate.py           # cross_validate() (stratified K-fold, out-of-fold predictions),
│   │                         # write_report() (weighted F1, per-class report, confusion matrix).
│   ├── logging_utils.py      # setup_logging(): console + log file.
│   ├── make_split.py         # One-time: writes split.csv (stratified, seeded holdout).
│   ├── train.py              # Training entry point (CV on train split, or --final on all data).
│   └── eval_holdout.py       # Scores the holdout by running the real predict.py as a subprocess.
│
├── model/                    # Committed trained artifact (model.joblib). Must be in the repo.
├── .cache/                   # Git-ignored: cached feature matrices, flattened holdout images.
├── Training_Set/             # Labeled training images (not committed).
│
├── Docs/                     # Project documentation and planning resources.
│   ├── Document1_Project_Brief.pdf       # Official brief, rules, grading, submission contract.
│   ├── implementation_plan.md            # Multi-phase roadmap and timelines.
│   └── brief_explained_and_techniques.md # Requirements analysis and classical vision techniques.
│
├── Research/
│   └── traffic_sign_forensic_eda.ipynb   # EDA and image forensics (lighting, glare, blur, occlusion);
│                                         # also where to check for duplicate images.
│
└── results/
    ├── result_1/             # Earlier run: predictions.csv, report.txt.
    └── result_N/             # Written by src.train / src.eval_holdout:
        ├── report.txt            # out-of-fold weighted F1, per-class report, confusion matrix
        ├── holdout_report.txt    # holdout score via predict.py
        ├── train.log             # CV run log
        └── train_final.log       # --final run log
```

---

## Data Flow

```
Training_Set/ → src/data.py → src/features.py (cached in .cache/) → src/evaluate.py (CV on train rows)
                                                   └→ src/train.py fit → model/model.joblib
predict.py → src/features.py + model/model.joblib → predictions.csv
split.csv → src/data.py (train / holdout / all)
```

---

## Workflow (run from the repo root; on Windows use `py -m ...`)

```
python -m src.make_split           # once; commit split.csv
python -m src.train                # CV on train rows + model fitted on train rows
python -m src.eval_holdout         # honest check through predict.py (use sparingly)
python -m src.train --final        # LAST step: refit on all data, then commit model/
python predict.py --input-dir <folder> --output-csv predictions.csv
```

- Modules in `src/` use relative imports, so run them with `-m` and dotted names. Running `python src/train.py` fails.
- Only `predict.py` is run as a plain file.

---

## Detailed File Descriptions

### Root Files

- **`predict.py`**: Entry point executed by the grader. Accepts exactly `--input-dir` and `--output-csv`, processes only names ending in `.png` (sorted for determinism), writes the header `file_name,class` and one row per image. Unreadable images, a failed predict, or a missing model give a fallback label instead of a crash.
- **`split.csv`**: Fixed manifest (`path,label,split`), paths relative to `Training_Set/`. Never regenerate casually, or holdout images can leak into training.
- **`_model.py`**: Baseline mock (`MemoryModel`) from early testing. Not part of the real pipeline.
- **`requirements.txt` & `req.txt`**: Dependency lists (e.g. `opencv-python-headless`, `joblib`, `numpy`, `scikit-learn`, `scikit-image` if used). Pin scikit-learn and numpy to the versions used for training.

### `src/`

- **`config.py`**: Single source for paths, seed, fold count, image size, holdout fraction and class names. Do not hard-code these elsewhere.
- **`data.py`**: Knows files, labels and the split manifest only. Adapt `scan_dataset()` if the label layout changes.
- **`features.py`**: Pure per-image functions. Bump `FEATURE_VERSION` whenever preprocessing or features change, or the cache serves stale data.
- **`model.py`**: Everything that learns from data lives in this sklearn `Pipeline`, so CV refits it per fold without leakage. The classifier step is named `clf`.
- **`evaluate.py`**: Stratified (or group-aware) K-fold; reports use out-of-fold predictions and weighted F1.
- **`train.py`**: Logs config, class counts, feature shape, per-fold scores and timings, and saves the model. `--final` skips CV and fits on all data. `--verbose` enables DEBUG logs.
- **`eval_holdout.py`**: Copies holdout images into a flat folder with unique names, runs `predict.py` from a different working directory, compares with true labels.

### `Docs/`, `Research/`, `results/`

See the tree above. `results/` holds run outputs and logs; nothing there is read by the pipeline.

---

## Rules for Agents

1. **Keep `predict.py` and `src/features.py` in sync.** Training and prediction must use the same preprocessing and feature code. Edit features only in `src/features.py`.
2. **No fitting in `features.py`.** Scalers, PCA, feature selection, class weighting, oversampling and augmentation belong inside the CV folds (`model.py` / `evaluate.py`), on training data only.
3. **`predict.py` never trains or splits** and must stay deterministic (fixed seeds, sorted file order). It must work from a fresh clone with no network access.
4. **Use CV for design decisions, the holdout sparingly.** Compare changes with `python -m src.train` (mean and std across folds, plus the per-class report). Run `eval_holdout` only at milestones and once for the final report. Do the `--final` refit last, since it makes the holdout no longer honest.
5. **Do not touch `split.csv`** without an explicit instruction from the user.
6. **Respect the brief.** Classical image processing and classical ML only; CPU only; Python 3.13; models committed in the repo (compressed if large); `requirements.txt`, `predict.py` and `model/` at the repo root.
7. **Check before declaring done:** `model/model.joblib` is committed, `requirements.txt` covers all imports, and a fresh-clone run of `predict.py` in a clean venv produces a valid CSV twice with identical output.

---

## Ignored / Generated Directories (Reference)

- **`Training_Set/`**: Raw labeled images (not committed).
- **`venv/`**: Local virtual environment.
- **`.cache/`**: Feature caches and the flattened holdout folder; safe to delete.
- **`model/`**: Serialized model (`.joblib`). Ignored in this document's descriptions only; it **must** be committed.
