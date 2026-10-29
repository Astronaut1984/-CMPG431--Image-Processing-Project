# Engineering Guidelines & Technical Strategy

This document outlines the operational boundaries, competition constraints, dataset insights, and architecture for the traffic sign recognition pipeline.

---

## 1. Operational Boundaries

- **Directory Scope:** All development and outputs reside strictly within `ali/`. Teammate folders (`Abdallah/`, `George/`, `Marwan/`), `Docs/`, `data_set/`, and root files are read-only.
- **Naming Conventions:** All directories and files created must use lowercase letters and underscores (`_`) only.
- **Python Environment:** Run using the `imageprocessing` environment. New package installations require explicit authorization.
- **Version Control:** Git commits and pushes are executed manually and intentionally.
- **Code & Documentation:** Keep implementations modular (`preprocess` → `segment` → `features` → `classify`) with transparent documentation of hyperparameter and architectural choices.

---

## 2. Technical Constraints & Submission Contract

- **Allowed Methods:** Classical image processing and classical machine learning only. Neural networks and deep learning models are strictly prohibited.
- **Primary Metric:** Ranked on **Weighted F1 Score** (`f1_score(average="weighted")`).
- **Autograder Contract (`predict.py`):**
  - CLI: `python predict.py --input-dir <path> --output-csv predictions.csv`
  - Input: Read only `.png` files; ignore other formats and hidden system files.
  - Output: CSV with header `file_name,class` containing integer strings `0` through `4`.
  - Runtime: Python 3.13, CPU-only, deterministic (`random_state=42`), strictly offline.
  - Robustness: Image-level `try/except` with fallback prediction (Class `1`) to avoid unhandled failures.

---

## 3. Dataset Profile & Defect Metrics

Analysis of 6,960 training images across 5 classes:

| Class | Name | Samples | Share | Key Visual Characteristics |
|:---:|:---|:---:|:---:|:---|
| **0** | Speed Limit 20 | 210 | 3.0% | Minority class. Red border ring, white disc, black digits `20`. |
| **1** | Speed Limit 30 | 2,220 | 31.9% | Majority class. Red border ring, white disc, black digits `30`. |
| **2** | No Heavy Trucks | 2,010 | 28.9% | Red border ring, white disc, red truck and black car icons. |
| **3** | Priority at Intersection | 1,320 | 19.0% | Red triangular border, white interior, black crossroad icon. |
| **4** | Go Straight | 1,200 | 17.2% | Blue circular disc, white border and arrow. |

### Photometric Defect Rates (from Forensic EDA):
- **Dark/Underexposed:** 30.53% (2,125 images with >10% dark pixels)
- **Glare/Overexposed:** 16.84% (1,172 images with >10% clipped pixels)
- **Low Contrast:** 18.43% (1,283 images with std < 25)
- **Severe Illumination Extremes (Combined):** 51.82% (3,607 images)
- **Blur:** Bottom 10% Laplacian variance $< 298.21$
- **Resolution:** $25 \times 25$ to $216 \times 203$ (median $44 \times 44$), all 3-channel RGB.

---

## 4. Pipeline Architecture: Dynamic Sample Triage & Adaptive Processing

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

## 5. Development Ledger

| Date | Phase | Milestone | Status | Notes |
|:---|:---|:---|:---:|:---|
| 2026-10-28 | Phase A | Dataset Understanding & Setup | In Progress | Beginning Phase A investigation and initial analysis. |
| 2026-10-28 | Phase A | Standard Pipeline & Evaluation Suite | Completed | Automated runner with auto-incrementing results in `run_pipeline.py`. |
| Pending | Phase A | Defect Catalog & Contact Sheets | Pending | Quantify defects per class. |
| Pending | Phase A | Stratified Train/Val Split | Pending | Generate reproducible train/validation index files (`seed=42`). |
| Pending | Phase B | Core Pipeline Modules (`src/`) | Pending | Decoupled preprocessing, segmentation, and feature extractors. |
| Pending | Phase B | Classical Model Training & Tuning | Pending | Train SVM / Random Forest models optimizing Weighted F1. |
