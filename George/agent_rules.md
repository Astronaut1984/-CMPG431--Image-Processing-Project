# Engineering Guidelines & Technical Strategy

This document outlines the operational boundaries, codebase structure, directory functions, competition constraints, dataset insights, and architecture for the traffic sign recognition pipeline.

---

## 1. Operational Boundaries

- **Directory Scope:** All development and outputs reside strictly within `George/`. Teammate folders (`Abdallah/`, `ali/`, `Marwan/`), `Docs/`, `Training_Set/`, and root files are read-only.
- **Naming Conventions:** All directories and files created must use lowercase letters and underscores (`_`) only.
- **Python Environment:** Run using the `venv` environment. New package installations require explicit authorization.
- **Version Control:** Git commits and pushes are executed manually and intentionally.
- **Code & Documentation:** Keep implementations modular (`preprocess` → `segment` → `features` → `classify`) with transparent documentation of hyperparameter and architectural choices.

---

## 2. Project Tree

```text
.
├── .gitignore                          # Git exclusion patterns (venv, caches, temp files)
├── README.md                           # Repository setup guide, dataset links, and grading instructions
├── _model.py                           # Template mock memory model used for submission harness testing
├── find_class_properties.py            # Dataset diagnostic utility (class counts, dimensions, color modes)
├── model.zip                           # Rudimentary instructor test model archive (to be replaced)
├── predict.py                          # Official autograder submission CLI prediction entry point
├── req.txt                             # Extra pip dependencies for automated grading environment
├── requirements.txt                    # Full frozen pip package dependency specifications
├── Abdallah/                           # Teammate Abdallah's research and pipeline module
│   ├── Docs/                           # Documentation and visual pipeline flowcharts
│   │   ├── README.md                   # Comprehensive technical report, ablations, and results
│   │   └── img/                        # Architecture diagrams, ablation charts, and defect examples
│   ├── pipeline/                       # Production pipeline modules
│   │   ├── __init__.py                 # Package marker
│   │   ├── augment.py                  # Synthetic defect generation and training data augmentation
│   │   ├── classifier.py               # TwoStageSignClassifier and SVM wrapper architectures
│   │   ├── config.py                   # Centralized pipeline configuration, paths, and hyperparameters
│   │   ├── data.py                     # Dataset loader, track/group parser, and sample caches
│   │   ├── features.py                 # Canonical feature extraction (HOG, LBP, color signatures)
│   │   ├── images.py                   # Image decoding, color transformations, and geometry ops
│   │   └── training.py                 # Multi-crop and augmented feature matrix assembly
│   ├── research/                       # Experimental scripts, ablations, sweeps, and stress tests
│   │   ├── __init__.py                 # Package marker
│   │   ├── cascade.py                  # Hierarchical cascade classifier experiments
│   │   ├── challenge.py                # Synthetic defect stress-testing suite
│   │   ├── error_gallery.py            # Visual failure analysis generator
│   │   ├── evaluate.py                 # Cross-validation and metric evaluation runner
│   │   ├── experiments.py              # Candidate pipeline specifications
│   │   ├── methods.py                  # Alternative preprocessing and feature methods
│   │   ├── sweep.py                    # Hyperparameter grid sweep runner
│   │   ├── variants.py                 # Architectural pipeline variants
│   │   └── results/                    # JSON experiment logs and metric records
│   ├── dummy.txt                       # Workspace marker
│   ├── model.joblib                    # Serialized trained two-stage model artifact (~10 MB)
│   ├── predict.py                      # Abdallah's autograder prediction entry point
│   ├── requirements.txt                # Workspace-specific requirements
│   └── train.py                        # Full model training and serialization script
├── ali/                                # Teammate Ali's research and exploratory workspace
│   ├── models/                         # Serialized model checkpoint storage (.gitkeep)
│   ├── results/                        # Auto-incremented experiment logs (result_1 to result_4)
│   │   ├── result_1/                   # Experiment iteration 1 (predictions.csv)
│   │   ├── result_2/                   # Experiment iteration 2 (predictions.csv, report.txt)
│   │   ├── result_3/                   # Experiment iteration 3 (predictions.csv, report.txt)
│   │   └── result_4/                   # Experiment iteration 4 (predictions.csv, report.txt)
│   ├── splits/                         # Stratified split definitions (.gitkeep)
│   ├── src/                            # Modular pipeline package (__init__.py)
│   ├── readme.md                       # Overview of Ali's module and runner instructions
│   ├── rules_and_approach.md           # Technical guidelines, approach, and task ledger
│   ├── run_pipeline.py                 # Automated pipeline runner with auto-incrementing results
│   └── traffic_sign_forensic_eda.ipynb # Forensic exploratory data analysis notebook
├── dev/                                # Empty scratchpad directory for local development and testing
├── Docs/                               # Course-level documentation and reference materials
│   ├── Document1_Project_Brief.pdf     # Official course assignment brief and grading specifications
│   ├── brief_explained_and_techniques.md # Section-by-section brief analysis and technique guide
│   └── implementation_plan.md          # Phased engineering roadmap and milestone tracker
├── George/                             # George's isolated workspace (OUR DIRECTORY)
│   ├── Docs/                           # Working analysis and defect documentation
│   │   ├── defects.md                  # Defect typology catalog and mitigation strategies
│   │   └── phase_A.md                  # Exploratory data analysis, dimensions, and class balance
│   └── agent_rules.md                  # Primary reference: rules, tree, architecture, and ledger
├── Marwan/                             # Teammate Marwan's workspace
│   └── dummy.txt                       # Workspace marker / placeholder
├── model/                              # Root model directory
│   └── sub_model.joblib                # Instructor-provided rudimentary template model artifact
├── src/                                # Empty project-level source directory intended for shared modules
└── Training_Set/                       # Raw dataset directory containing training images (Classes 0-4)
```

---

## 3. Directory & Important File Guide

### 3.1 Root Directory Files

- **`predict.py`**: The autograder prediction entry point required by the course submission contract. Executes CLI: `python predict.py --input-dir <path> --output-csv predictions.csv`. Reads input `.png` images, loads the serialized model from disk or `model.zip`, computes feature representations, and outputs a CSV (`file_name,class`) with a graceful fallback mechanism (`FALLBACK_LABEL = "1"`) on errors.
- **`_model.py`**: Contains `MemoryModel`, an instructor-provided reference mock model used in the starter submission template to verify test harnesses without training a heavy model.
- **`model.zip`**: An archive containing the instructor-provided rudimentary mock model used to test pipeline and autograder functionality. It is a temporary placeholder and will be replaced by the team's final trained model.
- **`find_class_properties.py`**: Dataset inspection utility that locates the dataset folder, tallies images per class, verifies image dimensions, and inspects pixel modes to confirm images are standard 3-channel RGB without alpha channels.
- **`requirements.txt` & `req.txt`**: Package dependency manifests. `req.txt` lists additional dependencies required by the autograder upon cloning (e.g., `opencv-python`, `scikit-learn`, `joblib`, `Pillow`, `xgboost`, `lightgbm`, `catboost`).
- **`README.md`**: Project setup guide containing Google Drive links for the raw dataset and submission template, along with virtual environment setup steps.
- **`.gitignore`**: Git rule file ignoring Python bytecache (`__pycache__`), virtual environments (`venv/`), OS metadata, and intermediate files.

---

### 3.2 `George/` (Our Workspace)

This directory is our strictly isolated development space. All George code, pipelines, experiments, and artifacts must reside here.

- **`agent_rules.md`**: The master strategy and engineering reference document. Contains operating boundaries, repository structure, directory guide, competition constraints, dataset profiles, pipeline architecture, and the development milestone ledger.
- **`Docs/phase_A.md`**: Documentation covering Phase A exploratory analysis, detailing sample counts (6,960 total), dimension boundaries ($25 \times 25$ to $216 \times 203$), file naming conventions (`<class>_<track>_<frame>.png`), and background variance.
- **`Docs/defects.md`**: Catalog of image defects identified in the training set (glare, occlusion, motion/optical blur, uneven lighting, over-exposure, unequal dimensions) and their prospective mitigation techniques.

---

### 3.3 `Docs/` (Project Specifications & Technical Guidance)

Shared course-level reference documents providing requirements, constraints, and mathematical/algorithmic ideas.

- **`Document1_Project_Brief.pdf`**: The official course brief defining submission rules, deadlines, ranking metric (Weighted F1), disallowed techniques (deep learning / multi-layer neural networks), and oral defense expectations.
- **`brief_explained_and_techniques.md`**: Detailed translation of the project brief into concrete engineering tasks. Details class visual signatures, classical computer vision methods (color thresholding, CLAHE, morphological operations, contour analysis), feature descriptors (HOG, LBP, Hu moments), and classification strategies.
- **`implementation_plan.md`**: Strategic engineering roadmap divided into phases: Data Audit, Modular Baseline Pipeline, Defect-Specific Robustness, Model Tuning & Ensembling, and Final Verification.

---

### 3.4 `Abdallah/` (Teammate Abdallah's Module)

A fully developed classical pipeline workspace featuring track-grouped cross-validation, data augmentation, two-stage classification, and ablation experiments.

- **`train.py`**: Full training script. Loads the 6,960 training images, synthesizes defect and multi-crop augmented samples (~29,940 rows), extracts stage-1 and digit features, fits the models, and serializes the resulting classifier to `model.joblib`.
- **`predict.py`**: Standalone autograder CLI predictor implementing image decoding, feature extraction, and batch inference using `model.joblib`.
- **`model.joblib`**: Serialized two-stage classifier artifact (~10.0 MB) achieving 0.9949 Weighted F1 on track-grouped 5-fold CV.
- **`pipeline/`**: Modular production package:
  - `config.py`: Central hyperparameters, crop ratios, feature parameters, and class mapping.
  - `data.py`: Dataset loading, GTSRB track ID extraction, and memory caching.
  - `images.py`: Image reading/decoding, color-space conversions, and geometry normalization.
  - `features.py`: Feature extractors (canonical stage-1 HOG/color descriptors and specialized interior digit features).
  - `augment.py`: Synthetic defect injectors (glare discs, polygon occlusions, blur, noise, shadow).
  - `classifier.py`: `TwoStageSignClassifier` definition (Stage 1 broad classifier + Stage 2 specialized Speed 20 vs 30 resolver).
  - `training.py`: Feature extraction pipelines over augmented and multi-crop datasets.
- **`research/`**: Research suite for hyperparameter optimization and validation:
  - `sweep.py`, `experiments.py`, `methods.py`, `variants.py`: Scripts defining and sweeping feature/classifier combinations.
  - `challenge.py`: Stress-testing harness applying unseen synthetic defects to evaluate model robustness.
  - `error_gallery.py`: Generates visual error reports of misclassified validation signs.
  - `evaluate.py`: Grouped cross-validation evaluation harness.
  - `results/`: Directory storing serialized JSON logs of all sweep and cross-validation runs.
- **`Docs/`**: Documentation including `README.md` (comprehensive performance and experiment log) and `img/` (visual flowcharts, pipeline diagrams, and ablation graphs).

---

### 3.5 `ali/` (Teammate Ali's Module)

A research and pipeline workspace focusing on forensic data analysis, experiment tracking, and automated pipeline execution.

- **`run_pipeline.py`**: Automated evaluation runner that scans dataset images, runs predictions through the current model, calculates evaluation metrics (Accuracy, Weighted F1, confusion matrix), and logs outputs into auto-incrementing result folders.
- **`traffic_sign_forensic_eda.ipynb`**: Comprehensive forensic exploratory data analysis notebook analyzing photometric defect frequencies, brightness histograms, clipping ratios, and contrast variations across all classes.
- **`rules_and_approach.md` & `readme.md`**: Ali's internal workflow rules, technical approach, and task tracking ledger.
- **`results/`**: Chronological experiment output folders (`result_1/` to `result_4/`) containing `predictions.csv` and evaluation `report.txt`.
- **`models/`**, **`splits/`**, **`src/`**: Subdirectories for model storage, stratified train/validation split definitions, and modular source code.

---

### 3.6 `Marwan/` (Teammate Marwan's Workspace)

- **`dummy.txt`**: Placeholder file marking teammate Marwan's designated isolated workspace directory.

---

### 3.7 Shared & Infrastructure Directories

- **`model/`**: Root model storage directory containing `sub_model.joblib` (the template baseline model artifact). Will host final candidate submission weights.
- **`src/`**: Shared project-level source folder reserved for shared utilities or joint modules across team members.
- **`dev/`**: Empty scratchpad directory for intermediate development experiments, quick tests, and prototyping.
- **`Training_Set/`**: The complete training image dataset containing 6,960 PNG images structured into 5 class subfolders (`0`, `1`, `2`, `3`, `4`).

---

## 4. Technical Constraints & Submission Contract

- **Allowed Methods:** Classical image processing and classical machine learning only. Neural networks and deep learning models are strictly prohibited (With an exception: neural networks are allowed only if they have one layer and the input is the image features rather than the raw image).
- **Primary Metric:** Ranked on **Weighted F1 Score** (`f1_score(average="weighted")`).
- **Autograder Contract (`predict.py`):**
  - CLI: `python predict.py --input-dir <path> --output-csv predictions.csv`
  - Input: Read only `.png` files; ignore other formats and hidden system files.
  - Output: CSV with header `file_name,class` containing integer strings `0` through `4`.
  - Runtime: Python 3.13, CPU-only, deterministic (`random_state=42`), strictly offline.
  - Robustness: Image-level `try/except` with fallback prediction (Class `1`) to avoid unhandled failures.

---

## 5. Dataset Profile & Defect Metrics

Analysis of 6,960 training images across 5 classes:

| Class | Name                     | Samples | Share | Key Visual Characteristics                                      |
| :---: | :----------------------- | :-----: | :---: | :-------------------------------------------------------------- |
| **0** | Speed Limit 20           |   210   | 3.0%  | Minority class. Red border ring, white disc, black digits `20`. |
| **1** | Speed Limit 30           |  2,220  | 31.9% | Majority class. Red border ring, white disc, black digits `30`. |
| **2** | No Heavy Trucks          |  2,010  | 28.9% | Red border ring, white disc, red truck and black car icons.     |
| **3** | Priority at Intersection |  1,320  | 19.0% | Red triangular border, white interior, black crossroad icon.    |
| **4** | Go Straight              |  1,200  | 17.2% | Blue circular disc, white border and arrow.                     |

### Photometric Defect Rates (from Forensic EDA):

- **Dark/Underexposed:** 30.53% (2,125 images with >10% dark pixels)
- **Glare/Overexposed:** 16.84% (1,172 images with >10% clipped pixels)
- **Low Contrast:** 18.43% (1,283 images with std < 25)
- **Severe Illumination Extremes (Combined):** 51.82% (3,607 images)
- **Blur:** Bottom 10% Laplacian variance $< 298.21$
- **Resolution:** $25 \times 25$ to $216 \times 203$ (median $44 \times 44$), all 3-channel RGB.

---

## 6. Pipeline Architecture: Dynamic Sample Triage & Adaptive Processing

A decoupled, adaptive design that inspects physical properties before constructing a tailored processing recipe:

```
[Raw Input Sample]
    → [Stage 0: Pre-Flight Diagnostic Triage] (O(1) probe of Illumination, Resolution, Blur, and Chromaticity)
        ├── [Class 4 Fast-Path]             (High blue saturation -> immediate Class 4 prediction)
        └── [Red-Group Adaptive Pipeline]
            → [Stage 1: Adaptive Preprocessing] (Dynamic Gamma [0.65-1.25] + LAB L-channel CLAHE [1.5-3.2] + Bilateral Denoise)
            → [Stage 2: Calibrated Segmentation] (Decoupled dual-range HSV wraparound [0,10]|[170,180] + Adaptive Saturation floor)
            → [Stage 3: Canonical Feature Extractor] (Dual-mode 64x64 INTER_AREA/CUBIC + 1,764-dim HOG + Contour Geometry)
            → [Stage 4: Classification]             (StandardScaler + Class-Weighted Linear/RBF SVM / Random Forest)
```

1. **Stage 0 (Pre-Flight Triage):** Rather than a static one-size-fits-all pipeline, an $O(1)$ diagnostic probe measures brightness, blur (Laplacian variance), scale, and blue saturation to dispatch the sample to its tailored branch.
2. **Adaptive Preprocessing:** Under deep shadows, applies non-linear gamma expansion ($\gamma=0.65$) and lifts CLAHE clip limit to $3.2$; for high-ISO sensor grain, tunes bilateral filtering ($\sigma \in [45, 85]$).
3. **Calibrated Segmentation:** Uses decoupled dual-range red masks (`[0, 10] | [170, 180]`) with dynamic saturation floors ($S \ge 35$ for shadows) to prevent blue sky background contamination and capture closed outer contours.
4. **Canonical Feature Normalization:** Resamples to $64 \times 64$ via `INTER_AREA` (downsampling high-res to kill moiré) or `INTER_CUBIC` (upsampling low-res to soften staircase steps), generating a scale-invariant 1,764-dimensional HOG descriptor vector.
5. **Classification & Validation:** Evaluated via 5-Fold Stratified Cross-Validation with `class_weight='balanced'` to prevent majority class bias on minority Class 0 (3.0%).

---

## 7. Development Ledger

| Date       | Phase   | Milestone                            |   Status    | Notes                                                                 |
| :--------- | :------ | :----------------------------------- | :---------: | :-------------------------------------------------------------------- |
| 2026-10-28 | Phase A | Dataset Understanding & Setup        | In Progress | Beginning Phase A investigation and initial analysis.                 |
| 2026-10-28 | Phase A | Standard Pipeline & Evaluation Suite |  Completed  | Automated runner with auto-incrementing results in `run_pipeline.py`. |
| Pending    | Phase A | Defect Catalog & Contact Sheets      |   Pending   | Quantify defects per class.                                           |
| Pending    | Phase A | Stratified Train/Val Split           |   Pending   | Generate reproducible train/validation index files (`seed=42`).       |
| Pending    | Phase B | Core Pipeline Modules (`src/`)       |   Pending   | Decoupled preprocessing, segmentation, and feature extractors.        |
| Pending    | Phase B | Classical Model Training & Tuning    |   Pending   | Train SVM / Random Forest models optimizing Weighted F1.              |
