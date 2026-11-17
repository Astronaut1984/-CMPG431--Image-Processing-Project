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
    → [Stage 0: Pre-Flight Diagnostic Triage] (O(1) probe of Illumination, Resolution, Blur, Fractures, and Compound Clutter)
        ├── [Class 4 Fast-Path]                 (High blue saturation -> immediate Class 4 prediction)
        └── [Red-Group Tailored Branches]
            ├── [Branch 1: Compound Clutter]    (Min Dim <= 34px & Bimodal Red Peak -> Vertical Valley Cut + Centrality Scoring)
            ├── [Branch 2: Glare Fracture]      (Specular > 0.3% / Disjoint Red >= 3 -> 5x5 Scaled Close + Multi-Fragment Hull)
            ├── [Branch 3: Deep Shadow]         (Dark > 25% or Mean V < 65 -> Gamma=0.65 + CLAHE=3.2 + S_min=35)
            └── [Branch 4: Standard Multi-Feat] (Balanced Lighting -> CLAHE=2.0 + Standard 3x3 Ellipse Close)
        → [Stage 3: Canonical Feature Extractor] (Dual-mode 64x64 INTER_AREA/CUBIC + 1,764-dim HOG + Contour Geometry)
        → [Stage 4: Classification]             (StandardScaler + Class-Weighted Linear/RBF SVM / Random Forest)
```

### Forensic Defect Handling & Comparative Filter Analysis (3 Best vs 2 Bad Choices)

| Challenge / Defect | Diagnostic Probe (How to Detect) | Top 3 Recommended Solutions | 2 Catastrophic Bad Choices |
|---|---|---|---|
| **1. Illumination Extremes & Shadows** | Dark ratio $> 25\%$ or Mean $V < 65$ | 1. **LAB L-channel CLAHE** (`clip=2.5`, `grid=(8,8)`)<br>2. Multi-Scale Retinex (MSRCR)<br>3. Adaptive Gamma Correction ($\gamma=0.65$) | 1. Independent per-channel RGB equalization (shifts hue)<br>2. Global grayscale equalization (over-amplifies noise) |
| **2. High-Frequency Sensor Noise** | Laplacian variance $< 200$ | 1. **Bilateral Filter** (`d=5`, $\sigma=75$)<br>2. Fast Non-Local Means (`fastNlMeans`)<br>3. Median Filter ($3 \times 3$) | 1. Large Gaussian/Box blur ($k \ge 7$, blurs digit strokes)<br>2. Naive unsharp masking (amplifies noise $\propto \omega^2$) |
| **3. Color Wraparound & Sky Confusion** | Outdoor scene / red border | 1. **Decoupled Dual-Range HSV** (`[0,10]` & `[170,180]`)<br>2. Excess-Red Index ($2R - G - B$) with Otsu<br>3. CIE Lab color distance ($\Delta E^*$) | 1. Single-interval red (`[0, 10]`, loses $>45\%$ red)<br>2. Coupled Red+Blue unified mask (fuses blue sky into triangles) |
| **4. Extreme Scale Variation ($25\text{--}216$ px)** | $\min(H, W) < 45$ px vs $\ge 45$ px | 1. **Dual-Mode Normalization** (`INTER_AREA` / `CUBIC`)<br>2. Convex Hull Regularization<br>3. Multi-Scale Gaussian Pyramid | 1. Nearest-neighbor resize (`INTER_NEAREST`, jagged steps)<br>2. Variable-resolution feature extraction without normalization |
| **5. Specular Glare Streaks & Fractured Rings** | Specular pixels ($V > 215, S < 50$) $> 0.3\%$ or disjoint red contours $\ge 3$ | 1. **Multi-Fragment Convex Hull Fusion**<br>2. Adaptive Scaled Closing ($5 \times 5$ / $7 \times 7$ ellipse)<br>3. Fast Marching Inpainting (`cv2.INPAINT_TELEA`) | 1. Morphological opening before closing (widens fracture)<br>2. Naive `max(cnts)` without bridging (loses $>60\%$ of ring) |
| **6. Compound Multi-Sign Clutter (<34px)** | $\min(H, W) \le 34$ px and bimodal vertical red peak ($P_{\text{top}}/P_{\text{bot}} > 0.6$) | 1. **Vertical Valley Cut Clutter Separation**<br>2. Centrality-Weighted Contour Scoring<br>3. Pre-morphology bicubic canvas upsampling ($29 \to 64$ px) | 1. Blind area maximization (`max(cnts)`, locks onto top clutter)<br>2. Large structuring element ($k \ge 5$) on raw 29px (fuses signs) |

1. **Stage 0 (Pre-Flight Triage):** Rather than a static one-size-fits-all pipeline, an $O(1)$ diagnostic probe measures brightness, blur (Laplacian variance), scale, specular streaks, and vertical red distribution to dispatch each sample to its tailored recipe.
2. **Adaptive Preprocessing & Segmentation:** Under deep shadows, applies gamma expansion ($\gamma=0.65$); for fractured rings, applies multi-fragment convex hull fusion; for compound low-res signs, applies vertical valley cut clutter separation.
3. **Canonical Feature Normalization:** Resamples to $64 \times 64$ via `INTER_AREA` (downsampling high-res to kill moiré) or `INTER_CUBIC` (upsampling low-res to soften staircase steps), generating a scale-invariant 1,764-dimensional HOG descriptor vector.
4. **Classification & Validation:** Evaluated via 5-Fold Stratified Cross-Validation with `class_weight='balanced'` to prevent majority class bias on minority Class 0 (3.0%).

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
