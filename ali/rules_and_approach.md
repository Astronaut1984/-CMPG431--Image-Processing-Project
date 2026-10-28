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
- **Dark/Underexposed:** 22.5%
- **Glare/Overexposed:** 15.6%
- **Low Contrast:** 18.4%
- **Blur:** Bottom 10% Laplacian variance $< 298.2$
- **Resolution:** $25 \times 25$ to $216 \times 203$ (median $44 \times 44$), all 3-channel RGB.

---

## 4. Pipeline Architecture

A decoupled, four-stage design built for rapid adaptation:

```
[Raw Input] 
    → [Stage 1: Preprocessing]      (Light bilateral denoise + CLAHE on LAB L-channel + 64x64 resize)
    → [Stage 2: Segmentation]       (HSV color thresholding with red hue wraparound + contour detection)
    → [Stage 3: Feature Extraction] (Color histograms + contour geometry + interior HOG descriptors)
    → [Stage 4: Classification]     (StandardScaler + balanced classical model: SVM / Random Forest / Boosting)
```

1. **Preprocessing:** Normalize illumination variation via CLAHE on the L-channel without corrupting chromatic information; filter high-frequency sensor noise.
2. **Segmentation:** Extract sign region using calibrated HSV masks (accounting for red wrap at 0/180) and largest valid contour, with full-frame fallback on low-confidence masks.
3. **Features:**
   - **Color:** Distinguishes Class 4 (blue).
   - **Geometry:** Polygon vertex approximation (`approxPolyDP`) and circularity isolate Class 3 (triangular).
   - **Interior HOG & Density:** Differentiates the red-circle group (`0` vs `1` vs `2`) via gradient orientation histograms over the inner disc.
4. **Validation Strategy:** 5-Fold Stratified Cross-Validation with class weighting to address the 3.0% representation of Class 0.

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
