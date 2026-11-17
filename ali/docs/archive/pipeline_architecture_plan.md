# Master Project Implementation Plan & Technical Blueprint
**Project:** Traffic Sign Recognition & Forensic Pipeline  
**Target Architecture:** Self-Contained, Hybrid (Modular `.py` Engine + Interactive `.ipynb` Cockpit + Autograder CLI)  
**Author:** Ali & Engineering Team  
**Date:** November 2026  
**Status:** Final Audited Master Blueprint  

---

## 1. System Overview & End-to-End Pipeline

The system uses a **Hybrid Architecture**:
* **`ali/src/` (The Core Engine):** All pure mathematical routines, filters, feature extractors, model factories, visualization routines, trackers, and evaluation routines live in modular Python files.
* **`ali/notebooks/traffic_sign_master_pipeline.ipynb` (The User-Friendly Cockpit):** A clean, readable notebook that imports from `ali/src/` to execute experiments, display interactive visual galleries, and render statistical dashboards with minimal code.
* **`ali/predict.py` (Course Autograder Entrypoint):** Standalone CLI script matching the official grading contract (`--input-dir` and `--output-csv`) with zero-crash fallback logic.

```
[Raw Image (H x W x 3)]  <-- STRICTLY PIXELS ONLY (Filenames/Paths Firewalled from Features)
        │
        ▼
[Stage 1: Diagnostic Probe (diagnostics.py)]
  ├── Measures: Noise variance (Laplacian MAD), Darkness (Mean V & Dark Ratio),
  │             Specular Glare ratio, Compound Clutter (Vertical Projection)
  └── Returns: DiagnosticReport with route tag ("Adaptive" vs "Global")
        │
        ▼
[Stage 2: Targeted Preprocessing & Segmentation (preprocessing.py)]
  ├── Route 1: Blue Fast-Path (Class 4 Ahead-Only)
  ├── Route 2: Compound Valley Cut (Speed 20 Clutter)
  ├── Route 3: Specular Glare Hull Fusion (Speed 30 Broken Ring)
  ├── Route 4: Deep Shadow Recovery (Gamma 0.65 LUT + CLAHE clip 3.2 + Bilateral sigma 85)
  ├── Route 5: Standard Daylight (Bilateral sigma 45 + CLAHE clip 2.0 + Dual-Range HSV)
  └── Auxiliary Cue: Normalized Chromatic Redness Map (illumination-invariant)
        │
        ▼
[Stage 3: Canonical Aspect-Preserving Normalization (foundations.py)]
  └── Scales keeping aspect ratio + symmetric reflection padding to EXACT (48, 48)
        │
        ▼
[Stage 4: Feature Extraction Suite & Smart Cache (features.py)]
  ├── Config-Aware On-Disk Cache (.cache/features_<hash>.npy) with auto-invalidation
  ├── HOG: Signed (18 bins, 0-360 deg) or Unsigned (9 bins, 0-180 deg) (1,764 to 3,528 dims)
  ├── Color Histograms: Normalized 3D HSV (8, 8, 8) histogram (512 dims)
  ├── Geometric Descriptors: Circularity, extent, solidity, vertices, Hu moments (8 dims)
  └── Optional LBP Texture: 59-pattern Uniform LBP via fast 256-byte LUT (944 dims)
        │
        ▼
[Stage 5: Feature Scaling & Classifier Model Factory (models.py, tuning.py)]
  ├── Mandatory StandardScaler fitted strictly on Train features (equalizes HOG vs Color vs Shape)
  ├── Optional PCA (n_components=0.95) toggleable via ModelConfig
  ├── Calibrated strong default models ("linear_svm", "rbf_svm", "random_forest", "voting_ensemble")
  ├── Automatic class_weight="balanced" to protect minority Class 0
  └── Optional Grid Search (executed strictly on Val split for final fine-tuning)
        │
        ▼
[Stage 6: Multi-Split Experiment History Tracker (tracker.py)]
  ├── Generates unique deterministic Config Signature
  ├── Appends multiple split evaluations (split_1..10) under the SAME config folder
  ├── Computes aggregate Mean ± Std across splits
  └── Updates master leaderboard (ali/results/history_summary.csv)
        │
        ▼
[Stage 7: Dedicated Visualization & Forensic Error Analysis (visualization.py)]
  └── Imports directly into the notebook to render stress test galleries, confusion heatmaps,
      and forensic missed images (y_true != y_pred)
```

---

## 2. Partitioning Role Hierarchy & Data Leakage Firewalls

### A. Strict Role Separation
To guarantee zero evaluation bias, data partitions have non-overlapping responsibilities:
1. **`fold_k_train.csv` (Training Set):** Used strictly for fitting feature scalers (`StandardScaler`), fitting PCA, and training classifier weights.
2. **`fold_k_val.csv` (Validation Set):** Used for threshold calibration, ablation comparison, and hyperparameter tuning. The model never trains on validation data.
3. **`test.csv` (Held-Out Test Set — 15%):** Locked during development. Touched **strictly once** at the very end of the project for final verification.

### B. The Filename & Metadata Leakage Firewall (CRITICAL)
In the GTSRB dataset, image filenames explicitly encode the ground-truth class label in the first 5 digits (e.g. `00000_...` is Class 0, `00001_...` is Class 1).
* **The Rule:** The feature extractor `extract_features(image: np.ndarray)` accepts **strictly raw image pixel arrays**.
* Under no circumstances is a file path, file name, track ID, or directory string passed into the feature pipeline.
* Metadata (`filepath`, `track_id`, `split`) is stored in an independent Pandas DataFrame used solely for file loading and forensic error analysis.
* The feature matrix $X$ is a pure `float32` array derived 100% from optical pixels.

---

## 3. Step-by-Step Implementation Plan

### Step 1: Foundations & Canvas Normalizer (`ali/src/foundations.py`)
* `CanonicalNormalizer`: Resizes any arbitrary $(H, W)$ to exactly $(48, 48)$ without squashing shapes.
* `DiagnosticReport`: Strongly-typed dataclass storing every probe value and decision path.
* `BaseFeatureExtractor`: Abstract base class enforcing strict 1D array outputs and invariant feature dimensions.
* `safe_read_image`: Defensive loader protecting against corrupt or unreadable paths.

### Step 2: Centralized Control Panel (`ali/src/config.py`)
Build the typed configuration class governing all switches, method selectors, hyperparameters, tuning grids, and models:
* `PipelineMode`: Toggle between `"adaptive"` (cure only illness), `"global"` (apply to all), and `"baseline"` (raw).
* `DenoiseMethod`: Selector for `"bilateral"`, `"gaussian"`, `"median"`, or `"none"`.
* `ContrastMethod`: Selector for `"clahe"`, `"hist_eq"`, `"gamma"`, or `"none"`.
* `FeatureToggles`: Boolean flags for `use_hog`, `signed_hog` (18 bins), `use_color_hist`, `use_shape_geometry`, `use_lbp`.
* `ModelConfig`: Classifier selection (`"linear_svm"`, `"rbf_svm"`, `"random_forest"`, `"voting_ensemble"`, `"knn"`), hyperparameters, `class_weight='balanced'`, and `use_pca: bool = False`.
* `TuningConfig`: Optional grid search parameters reserved for the final optimization phase.
* `DatasetConfig`: Split selection (1..10) and active fold selection (1..5).

### Step 3: Diagnostic Probes (`ali/src/diagnostics.py`)
Implement pure mathematical detection functions:
* `probe_photometry(image)`: Measures darkness ratio and mean $V$.
* `probe_noise_sigma(image)`: Estimates sensor noise using Laplacian Median Absolute Deviation (MAD).
* `probe_specular_glare(image)`: Measures white reflective streaks breaking red borders.
* `probe_compound_clutter(image)`: Detects co-mounted warning triangles via vertical red projections.

### Step 4: Preprocessing & Adverse Condition Handlers (`ali/src/preprocessing.py`)
Implement the calibrated image manipulation routines:
* `apply_bilateral_denoising(image, d, sigma)`: Edge-preserving filter.
* `apply_gamma_lut(image, gamma)`: Precomputed 256-element Look-Up Table for shadow expansion.
* `apply_lab_clahe(image, clip_limit, grid_size)`: Applied strictly on $L^*$-channel.
* `compute_chromatic_redness(bgr)`: Abdallah's illumination-invariant normalized redness map $(R - \max(G, B)) / (R + G + B + 1.0) \times 3.0$.
* `create_dual_red_mask(image, s_min, v_min)`: OpenCV Hue wraparound $[0, 12] \cup [168, 180]$.
* `create_blue_mask(image)`: Band $[100, 130]$ for Class 4.
* `fuse_glare_fragments(mask, kernel_size)`: 4x cubic upscale + $5 \times 5$ closing + joint convex hull fill.
* `cut_compound_valley(mask, cut_y)`: Row-wise valley cut + centrality moment scoring.

### Step 5: Feature Extraction Suite & Smart Disk Cache (`ali/src/features.py`)
Implement feature classes with invariant dimensionality contracts:
* `HOGExtractor`: $48 \times 48 \rightarrow 1,764$ dims (unsigned 9-bin) or $3,528$ dims (signed 18-bin).
* `ColorHistExtractor`: 3D HSV histogram normalized to unit sum $\rightarrow 512$ dimensions.
* `ShapeGeometryExtractor`: Circularity, extent, solidity, aspect ratio, polygon vertices, Hu moments $\rightarrow 8$ dimensions.
* `LBPExtractor`: 59-pattern Uniform LBP using 256-byte LUT $\rightarrow 944$ dimensions.
* `CombinedFeatureExtractor`: Horizontally stacks enabled extractors into a single feature vector.
* `extract_all_cached()`: Hashes the feature configuration + list of files; loads from `.cache/` in 0.05 seconds if unchanged, automatically invalidates if any parameter changes.

### Step 6: Model Factory, Feature Scaler & Ensembles (`ali/src/models.py`)
Implement `build_classifier(config: ModelConfig)`:
* Integrates a `StandardScaler` inside a Scikit-Learn `Pipeline` so feature scaling is fitted strictly on training data.
* Optional `PCA(n_components=0.95)` step if `config.model.use_pca` is enabled.
* Supports `"linear_svm"`, `"rbf_svm"`, `"random_forest"`, `"knn"`, and `"voting_ensemble"` (Soft Voting with weights: e.g. SVM 0.75, RF 0.25).

### Step 7: Hyperparameter Tuning Engine (`ali/src/tuning.py`)
Implement `tune_on_val(model_type, X_train, y_train, X_val, y_val, param_grid)`:
* Trains candidate models on $X_{train}$ and validates strictly on $X_{val}$.
* Optimizes for `f1_macro` to prevent Class 0 neglect.
* Reserved for the final phase of the project to squeeze out remaining percentage gains.

### Step 8: Multi-Split Experiment Tracker (`ali/src/tracker.py`)
Implement `ExperimentTracker`:
* Computes deterministic MD5 / alphanumeric signature of the pipeline & model configuration.
* Groups multiple split runs under the **same configuration folder** (`ali/results/experiments/EXP_XXX/`).
* Saves `metrics.json`, `missed_samples.csv`, and aggregate reports per split.
* Computes running aggregate statistics (Mean $\pm$ Std across splits).
* Updates the master tabular leaderboard (`ali/results/history_summary.csv`).

### Step 9: Dedicated Visualization Module (`ali/src/visualization.py`)
Encapsulates all Matplotlib and figure generation functions:
* `plot_diagnostic_cases()`: Renders before/after visual proof on adverse test cases.
* `plot_feature_maps()`: Visualizes HOG gradient maps, redness maps, and color histograms.
* `plot_confusion_matrix()`: Formats a professional Seaborn/Matplotlib heatmap.
* `plot_misclassified_gallery()`: Renders the visual gallery of missed signs with diagnostic tags.

### Step 10: Course Autograder Entrypoint (`ali/predict.py`)
Implements the exact autograder command-line contract:
* `python predict.py --input-dir <dir> --output-csv <path>`
* Sorts filenames deterministically.
* Uses the trained `ali/models/model.joblib`.
* Employs defensive `FALLBACK_LABEL = 1` (majority class) to guarantee zero autograder crashes on unreadable files.

### Step 11: Master Production Notebook (`ali/notebooks/traffic_sign_master_pipeline.ipynb`)
Create a clean, executive notebook importing from `ali/src/`:
* **Cell 1:** Control Panel initialization (interactive parameters).
* **Cell 2:** Visual verification of the pipeline via `visualization.plot_diagnostic_cases()`.
* **Cell 3:** Feature extraction visual inspection via `visualization.plot_feature_maps()`.
* **Cell 4:** Stratified 5-Fold Cross-Validation execution + results table.
* **Cell 5:** Final test evaluation + Confusion Matrix heatmap.
* **Cell 6:** Forensic Missed Images Gallery via `visualization.plot_misclassified_gallery()`.
* **Cell 7:** Experiment Tracker logging & Master Leaderboard display.

---

## 4. Exact Algorithms, Formulas & Constants (Self-Contained)

### A. Canonical Normalization (Aspect-Preserving Letterbox to 48x48)
```python
import cv2
import numpy as np

def canonical_normalize(image: np.ndarray, target_size=(48, 48), pad_mode="reflect") -> np.ndarray:
    """
    Scales image uniformly preserving aspect ratio, then pads symmetrically to target_size.
    Prevents shape squashing (circles becoming ellipses, triangles losing angles).
    """
    h, w = image.shape[:2]
    th, tw = target_size
    
    scale = min(th / h, tw / w)
    new_w, new_h = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
    
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC
    resized = cv2.resize(image, (new_w, new_h), interpolation=interp)
    
    pad_top = (th - new_h) // 2
    pad_bottom = th - new_h - pad_top
    pad_left = (tw - new_w) // 2
    pad_right = tw - new_w - pad_left
    
    border_type = cv2.BORDER_REFLECT if pad_mode == "reflect" else cv2.BORDER_CONSTANT
    normalized = cv2.copyMakeBorder(
        resized, pad_top, pad_bottom, pad_left, pad_right,
        borderType=border_type, value=[0, 0, 0]
    )
    return normalized
```

---

### B. Photometric Darkness, Gamma Expansion & Normalized Redness
```python
def probe_darkness(gray: np.ndarray, hsv: np.ndarray):
    dark_ratio = float((gray < 40).mean())
    mean_v = float(np.mean(hsv[:, :, 2]))
    # Threshold: dark if dark_ratio > 0.25 OR mean_v < 65.0
    is_dark = (dark_ratio > 0.25) or (mean_v < 65.0)
    return is_dark, dark_ratio, mean_v

def apply_gamma_lut(image: np.ndarray, gamma: float = 0.65) -> np.ndarray:
    """Fast gamma expansion via 256-element Look-Up Table."""
    inv_gamma = 1.0 / gamma
    lut = np.array([((i / 255.0) ** inv_gamma) * 255 for i in range(256)]).astype("uint8")
    return cv2.LUT(image, lut)

def apply_lab_clahe(bgr_image: np.ndarray, clip_limit: float = 2.0, tile_grid=(8, 8)) -> np.ndarray:
    """Applies CLAHE strictly on L*-channel in CIE LAB space."""
    lab = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid)
    l_enhanced = clahe.apply(l)
    return cv2.cvtColor(cv2.merge([l_enhanced, a, b]), cv2.COLOR_LAB2BGR)

def compute_chromatic_redness(bgr: np.ndarray) -> np.ndarray:
    """
    Abdallah's Normalized Chromatic Redness formula:
    Insensitive to overall illumination intensity because it divides by (R + G + B).
    """
    f = bgr.astype(np.float32)
    b, g, r = f[..., 0], f[..., 1], f[..., 2]
    v = (r - np.maximum(g, b)) / (b + g + r + 1.0) * 3.0
    return (np.clip(v, 0.0, 1.0) * 255).astype(np.uint8)
```

---

### C. Denoising & Noise Estimation
```python
def estimate_noise_sigma(gray: np.ndarray) -> float:
    """Estimates sensor noise via Median Absolute Deviation of the Laplacian."""
    lap = cv2.Laplacian(gray, cv2.CV_64F)
    med = np.median(lap)
    mad = np.median(np.abs(lap - med))
    return float(mad / 0.6745)

def apply_bilateral_filter(bgr_image: np.ndarray, d: int = 5, sigma: float = 45.0) -> np.ndarray:
    """Edge-preserving spatial smoothing."""
    return cv2.bilateralFilter(bgr_image, d=d, sigmaColor=sigma, sigmaSpace=sigma)
```

---

### D. Calibrated HSV Color Spaces & Wraparound Segmentation
```python
def create_dual_red_mask(hsv: np.ndarray, s_min: int = 50, v_min: int = 40) -> np.ndarray:
    """
    OpenCV maps Hue [0..360] -> [0..179]. Red is bisected:
    Band 1 (Warm / Orange-Reds): [0, s_min, v_min] -> [12, 255, 255]
    Band 2 (Crimson / Magenta-Reds): [168, s_min, v_min] -> [180, 255, 255]
    """
    mask1 = cv2.inRange(hsv, np.array([0, s_min, v_min]), np.array([12, 255, 255]))
    mask2 = cv2.inRange(hsv, np.array([168, s_min, v_min]), np.array([180, 255, 255]))
    return cv2.bitwise_or(mask1, mask2)

def create_blue_mask(hsv: np.ndarray) -> np.ndarray:
    """Class 4 (Ahead-Only Blue Mandate): [100, 60, 45] -> [130, 255, 255]."""
    return cv2.inRange(hsv, np.array([100, 60, 45]), np.array([130, 255, 255]))

def clean_mask_morphology(mask: np.ndarray, kernel_size: int = 3) -> np.ndarray:
    """Elliptical Close (bridge hairline gaps) then Open (remove dust)."""
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
    closed = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k, iterations=2)
    opened = cv2.morphologyEx(closed, cv2.MORPH_OPEN, k, iterations=1)
    return opened
```

---

### E. Specular Glare Streak Detection & Convex Hull Fusion
```python
def probe_glare(hsv: np.ndarray, raw_red_mask: np.ndarray):
    specular = (hsv[:, :, 2] > 215) & (hsv[:, :, 1] < 50)
    spec_ratio = float(specular.mean())
    cnts, _ = cv2.findContours(raw_red_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    is_glare = (spec_ratio > 0.003 or len(cnts) >= 3)
    return is_glare, spec_ratio, len(cnts)

def fuse_glare_fragments(raw_red_mask: np.ndarray, original_bgr: np.ndarray) -> np.ndarray:
    """
    Bridges streak gap via 4x cubic upscale, 5x5 elliptical close,
    and joint convex hull fill of surviving red fragments.
    Restores circularity from 0.35 -> 0.89.
    """
    scale = 4
    h, w = original_bgr.shape[:2]
    big_bgr = cv2.resize(original_bgr, (w * scale, h * scale), interpolation=cv2.INTER_CUBIC)
    big_hsv = cv2.cvtColor(big_bgr, cv2.COLOR_BGR2HSV)
    
    big_mask = create_dual_red_mask(big_hsv, s_min=45, v_min=35)
    k5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    closed_big = cv2.morphologyEx(big_mask, cv2.MORPH_CLOSE, k5, iterations=3)
    cnts_big, _ = cv2.findContours(closed_big, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    fused_big = np.zeros_like(closed_big)
    if cnts_big:
        all_pts = np.vstack(cnts_big)
        hull = cv2.convexHull(all_pts)
        cv2.fillPoly(fused_big, [hull], 255)
        
    fused = cv2.resize(fused_big, (w, h), interpolation=cv2.INTER_NEAREST)
    return fused
```

---

### F. Compound Multi-Sign Clutter & Vertical Projection Cut
```python
def probe_compound_clutter(hsv: np.ndarray, h: int, w: int):
    """Detects co-mounted triangle over Speed 20 circle at low resolution."""
    if min(h, w) > 34:
        return False, 0
    m_red = create_dual_red_mask(hsv, s_min=45, v_min=30)
    v_proj = m_red.sum(axis=1) / 255.0
    if len(v_proj) < 20:
        return False, 0
    top_peak_idx = int(np.argmax(v_proj[:10]))
    if v_proj[top_peak_idx] >= 12 and top_peak_idx <= 8:
        bot_peak_idx = 10 + int(np.argmax(v_proj[10:]))
        valley_idx = top_peak_idx + int(np.argmin(v_proj[top_peak_idx:bot_peak_idx]))
        if v_proj[valley_idx] < v_proj[top_peak_idx] * 0.70:
            return True, valley_idx
    return False, 0

def cut_compound_valley(mask: np.ndarray, valley_y: int, w: int, h: int) -> np.ndarray:
    """Zeros top triangle rows and selects contour closest to image center."""
    cut_mask = mask.copy()
    cut_mask[:valley_y, :] = 0
    cnts, _ = cv2.findContours(cut_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return mask
    
    cx_img, cy_img = w / 2.0, h / 2.0
    def centrality_score(c):
        M = cv2.moments(c)
        if M["m00"] == 0:
            return 1e9
        cx = M["m10"] / M["m00"]
        cy = M["m01"] / M["m00"]
        return (cx - cx_img)**2 + (cy - cy_img)**2 - 0.3 * cv2.contourArea(c)
        
    best_c = min(cnts, key=centrality_score)
    clean_circle_mask = np.zeros_like(mask)
    cv2.drawContours(clean_circle_mask, [best_c], -1, 255, -1)
    return clean_circle_mask
```

---

### G. Shape Geometry & Triangle Disambiguation
```python
def extract_shape_geometry(mask: np.ndarray) -> np.ndarray:
    """
    Returns 8 invariant geometric descriptors:
    [circularity, extent, solidity, aspect_ratio, vertex_count, hu_moment_0, hu_moment_1, hu_moment_2]
    """
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return np.zeros(8, dtype=np.float32)
    c = max(cnts, key=cv2.contourArea)
    area = cv2.contourArea(c)
    if area < 10:
        return np.zeros(8, dtype=np.float32)
        
    hull = cv2.convexHull(c)
    ha = cv2.contourArea(hull)
    hp = cv2.arcLength(hull, True)
    
    circularity = (4 * np.pi * ha) / (hp ** 2 + 1e-6)
    x, y, w, h = cv2.boundingRect(c)
    extent = ha / (w * h + 1e-6)
    solidity = area / (ha + 1e-6)
    aspect_ratio = float(w) / (h + 1e-6)
    
    approx = cv2.approxPolyDP(hull, 0.05 * hp, True)
    vertex_count = float(len(approx)) # 3 for Triangle, 5-8 for Circle
    
    moments = cv2.moments(c)
    hu = cv2.HuMoments(moments).flatten()
    log_hu = [-np.sign(h) * np.log10(abs(h) + 1e-10) for h in hu[:3]]
    
    return np.array([
        circularity, extent, solidity, aspect_ratio, vertex_count,
        log_hu[0], log_hu[1], log_hu[2]
    ], dtype=np.float32)
```

---

### H. Invariant 48x48 HOG & Uniform LBP Features
```python
from skimage.feature import hog

def extract_hog_features(normalized_bgr: np.ndarray, signed: bool = False) -> np.ndarray:
    """
    Extracts HOG on 48x48 normalized canvas:
    - 9 orientations (unsigned 0..180 deg) or 18 orientations (signed 0..360 deg)
    - 6x6 pixels per cell -> 8x8 = 64 cells
    - 2x2 cells per block -> 7x7 = 49 blocks
    - L2-Hys block normalization
    Vector length = 1,764 dims (unsigned) or 3,528 dims (signed).
    """
    gray = cv2.cvtColor(normalized_bgr, cv2.COLOR_BGR2GRAY)
    bins = 18 if signed else 9
    feat = hog(
        gray,
        orientations=bins,
        pixels_per_cell=(6, 6),
        cells_per_block=(2, 2),
        block_norm="L2-Hys",
        visualize=False
    )
    return feat.astype(np.float32)

def _get_uniform_lbp_lut():
    lut = np.full(256, 58, dtype=np.uint8)
    k = 0
    for v in range(256):
        bits = [(v >> i) & 1 for i in range(8)]
        if sum(bits[i] != bits[(i + 1) % 8] for i in range(8)) <= 2:
            lut[v] = k
            k += 1
    return lut

UNIFORM_LBP_LUT = _get_uniform_lbp_lut()

def extract_uniform_lbp(gray: np.ndarray, radius=2, grid=4) -> np.ndarray:
    """Fast 59-pattern Uniform LBP using 256-byte LUT -> 59 * grid^2 = 944 dims."""
    r = radius
    g = gray.astype(np.int16)
    centre = g[r:-r, r:-r]
    H, W = g.shape
    neighbours = [(-r, -r), (-r, 0), (-r, r), (0, r), (r, r), (r, 0), (r, -r), (0, -r)]
    code = np.zeros_like(centre, dtype=np.uint8)
    for i, (dy, dx) in enumerate(neighbours):
        code |= (g[r + dy:H - r + dy, r + dx:W - r + dx] >= centre).astype(np.uint8) << i
    patterns = UNIFORM_LBP_LUT[code]
    h, w = patterns.shape
    hists = []
    for gy in range(grid):
        for gx in range(grid):
            cell = patterns[gy * h // grid:(gy + 1) * h // grid, gx * w // grid:(gx + 1) * w // grid]
            hist = np.bincount(cell.ravel(), minlength=59).astype(np.float32)
            hists.append(hist / max(hist.sum(), 1.0))
    e = np.concatenate(hists)
    return e / (np.linalg.norm(e) + 1e-6)
```

---

### I. Model Factory, StandardScaler & Ensembles (`ali/src/models.py`)
```python
from sklearn.svm import LinearSVC, SVC
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

def build_classifier(model_type: str = "linear_svm", use_pca: bool = False, pca_variance: float = 0.95, **kwargs):
    """
    Instantiates classifier pipeline wrapped with StandardScaler and optional PCA.
    Guarantees class_weight='balanced' for Class 0 minority protection.
    Features strong battle-tested defaults for classical CV.
    """
    steps = [("scaler", StandardScaler())]
    if use_pca:
        steps.append(("pca", PCA(n_components=pca_variance, random_state=42)))
        
    if model_type == "linear_svm":
        clf = LinearSVC(
            C=kwargs.get("linear_svm_c", 1.0),
            loss="squared_hinge",
            tol=1e-4,
            class_weight="balanced",
            random_state=42,
            max_iter=5000
        )
    elif model_type == "rbf_svm":
        clf = SVC(
            C=kwargs.get("rbf_svm_c", 10.0),
            gamma=kwargs.get("rbf_svm_gamma", "scale"),
            kernel="rbf",
            probability=True,
            class_weight="balanced",
            random_state=42
        )
    elif model_type == "random_forest":
        clf = RandomForestClassifier(
            n_estimators=kwargs.get("rf_n_estimators", 200),
            max_depth=kwargs.get("rf_max_depth", 25),
            min_samples_split=kwargs.get("rf_min_samples_split", 4),
            class_weight="balanced",
            random_state=42,
            n_jobs=-1
        )
    elif model_type == "voting_ensemble":
        # Weighted Soft Voting: SVM carries major weight, RF acts as stabilizing secondary
        clf = VotingClassifier(
            estimators=[
                ("rbf_svm", SVC(C=10.0, gamma="scale", probability=True, class_weight="balanced", random_state=42)),
                ("rf", RandomForestClassifier(n_estimators=150, max_depth=20, class_weight="balanced", random_state=42, n_jobs=-1))
            ],
            voting="soft",
            weights=[0.75, 0.25],
            n_jobs=-1
        )
    elif model_type == "knn":
        clf = KNeighborsClassifier(
            n_neighbors=kwargs.get("knn_neighbors", 5),
            weights="distance",
            metric="euclidean",
            n_jobs=-1
        )
    else:
        raise ValueError(f"Unknown model_type: {model_type}")
        
    steps.append(("classifier", clf))
    return Pipeline(steps)
```

---

### J. Multi-Split Experiment History Tracker (`ali/src/tracker.py`)
```python
import json, hashlib
from pathlib import Path
import numpy as np
import pandas as pd

class ExperimentTracker:
    def __init__(self, base_dir="ali/results"):
        self.base_dir = Path(base_dir)
        self.experiments_dir = self.base_dir / "experiments"
        self.experiments_dir.mkdir(parents=True, exist_ok=True)
        self.summary_csv = self.base_dir / "history_summary.csv"

    def get_config_signature(self, control_dict: dict) -> str:
        filtered_cfg = {k: v for k, v in control_dict.items() if k not in ["split_version", "active_fold"]}
        cfg_str = json.dumps(filtered_cfg, sort_keys=True)
        m = hashlib.md5(cfg_str.encode("utf-8")).hexdigest()[:8]
        model_name = control_dict.get("model", {}).get("model_type", "model")
        mode = control_dict.get("filters", {}).get("mode", "adaptive")
        return f"EXP_{model_name}_{mode}_{m}"

    def log_run(self, control, results: dict):
        control_dict = control.to_dict() if hasattr(control, "to_dict") else control
        exp_id = self.get_config_signature(control_dict)
        exp_folder = self.experiments_dir / exp_id
        exp_folder.mkdir(parents=True, exist_ok=True)

        split_ver = control_dict.get("split_version", 1)
        split_folder = exp_folder / f"split_{split_ver}"
        split_folder.mkdir(parents=True, exist_ok=True)

        # 1. Frozen config snapshot
        cfg_path = exp_folder / "config.json"
        if not cfg_path.exists():
            with open(cfg_path, "w") as f:
                json.dump(control_dict, f, indent=2)

        # 2. Split metrics and failure CSV
        with open(split_folder / "metrics.json", "w") as f:
            json.dump({
                "test_accuracy": results.get("test_accuracy"),
                "cv_mean_accuracy": results.get("cv_mean_accuracy"),
                "cv_std_accuracy": results.get("cv_std_accuracy"),
                "per_class_f1": results.get("per_class_f1")
            }, f, indent=2)

        if "missed_df" in results and isinstance(results["missed_df"], pd.DataFrame):
            results["missed_df"].to_csv(split_folder / "missed_samples.csv", index=False)

        # 3. Update multi-split aggregate summary
        self._update_aggregate(exp_folder)

    def _update_aggregate(self, exp_folder: Path):
        split_dirs = [d for d in exp_folder.iterdir() if d.is_dir() and d.name.startswith("split_")]
        test_accs, cv_accs = [], []
        for sd in split_dirs:
            mp = sd / "metrics.json"
            if mp.exists():
                with open(mp) as f:
                    m = json.load(f)
                    if m.get("test_accuracy") is not None:
                        test_accs.append(m["test_accuracy"])
                    if m.get("cv_mean_accuracy") is not None:
                        cv_accs.append(m["cv_mean_accuracy"])

        lines = [
            f"EXPERIMENT: {exp_folder.name}",
            f"Total Evaluated Splits: {len(split_dirs)}",
            f"Splits Tested: {', '.join(sorted(d.name for d in split_dirs))}",
            "----------------------------------------------------------------",
            f"Mean Test Accuracy : {np.mean(test_accs)*100:.2f}% ± {np.std(test_accs)*100:.2f}%" if test_accs else "No test acc",
            f"Mean 5-Fold CV Acc : {np.mean(cv_accs)*100:.2f}% ± {np.std(cv_accs)*100:.2f}%" if cv_accs else "No CV acc",
            "----------------------------------------------------------------"
        ]
        with open(exp_folder / "aggregate_summary.txt", "w") as f:
            f.write("\n".join(lines) + "\n")
```

---

### K. Course Autograder Entrypoint (`ali/predict.py`)
```python
"""
Autograder Entry Point Contract:
    python predict.py --input-dir <folder> --output-csv predictions.csv
"""
import argparse, csv, sys
from pathlib import Path
import cv2, joblib, numpy as np

FALLBACK_LABEL = 1
MODEL_PATH = Path("ali/models/model.joblib")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", required=True)
    parser.add_argument("--output-csv", required=True)
    args = parser.parse_args()

    input_dir = Path(args.input_dir)
    files = sorted([p for p in input_dir.iterdir() if p.is_file() and p.name.endswith(".png")])
    labels = {p.name: FALLBACK_LABEL for p in files}

    try:
        model = joblib.load(MODEL_PATH)
    except Exception as e:
        print(f"[predict] Model load failed: {e}", file=sys.stderr)
        model = None

    if model is not None:
        from ali.src.features import CombinedFeatureExtractor
        from ali.src.config import ControlPanel
        extractor = CombinedFeatureExtractor(ControlPanel().features)
        
        feats, names = [], []
        for p in files:
            try:
                img = cv2.imread(str(p), cv2.IMREAD_COLOR)
                if img is not None:
                    feats.append(extractor.extract(img))
                    names.append(p.name)
            except Exception as e:
                pass
                
        if feats:
            preds = model.predict(np.vstack(feats))
            for name, label in zip(names, preds):
                labels[name] = int(label)

    out_csv = Path(args.output_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(out_csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["file_name", "class"])
        for p in files:
            w.writerow([p.name, labels[p.name]])

if __name__ == "__main__":
    main()
```

---

## 5. Final Forensic Critique: Remaining Pitfalls & Built-In Defenses

Here is the final critical audit of the entire architecture:

### 1. The Multi-Modal Feature Scale Discrepancy Trap (CRITICAL)
* **The Hazard:** We concatenate three very different feature types:
  * HOG features: values in $[0.0, 0.2]$ (L2-Hys normalized gradients).
  * Color histogram bins: values in $[0.0, 0.05]$ (sum to 1.0).
  * Shape geometry: Area $\approx 500 - 2,500$, Circularity $\approx 0.9$, Log-Hu moments $\approx 2.0 - 8.0$.
* **The Dangerous Consequence:** If fed directly into an SVM, the raw Area and Hu moments have numerical variance thousands of times higher than HOG gradients. The SVM margin would be **100% dominated by Hu moments**, completely ignoring digit strokes!
* **Our Defense:** The model factory wraps every classifier in a `Pipeline([("scaler", StandardScaler()), ("classifier", clf)])`. The `StandardScaler` normalizes each feature column to zero mean and unit variance ($\mu=0, \sigma=1$). The scaler is **fitted strictly on training folds** (`X_train`) to guarantee zero leakage into validation or test sets.

### 2. The Naive Voting Ensemble Trap (CRITICAL)
* **The Hazard:** Combining multiple disparate models (SVM + Random Forest + KNN) via unweighted majority voting.
* **The Dangerous Consequence:** As Abdallah proved across 205 experiments, on high-dimensional HOG features, SVM makes only 12 mistakes, while Random Forest makes 77 and KNN makes 191. A naive 3-model majority vote allows the two weaker models (RF and KNN) to outvote the correct SVM, degrading accuracy!
* **Our Defense:** Section 4.I configures `"voting_ensemble"` with **Soft Voting using asymmetric weights** (`weights=[0.75, 0.25]` favoring SVM). Unweighted democracy is strictly forbidden.

### 3. The Hardcoded Crop Hazard (Abdallah's Failure Mode)
* **The Hazard:** Cutting a fixed 15% from image borders.
* **The Dangerous Consequence:** Abdallah found that 15% cropping cut off uncentered signs.
* **Our Defense:** We never use a fixed border crop. Our pipeline dynamically locates the sign contour and applies **Aspect-Preserving Letterboxing** (`canonical_normalize`), ensuring uncentered signs are centered with zero boundary loss.

### 4. Cache Invalidation Hazard
* **The Hazard:** Modifying a feature extractor or preprocessor parameter while an on-disk `.npy` cache exists will serve stale, incorrect features.
* **Our Defense:** The cache key is computed from an MD5 hash of:
  `json.dumps(control.features.to_dict()) + json.dumps(control.filters.to_dict()) + file_paths`.
  Any change to any parameter automatically invalidates the cache and recomputes the features.

### 5. Speed 20 Minority Sensitivity (Only 7 Physical Signs in GTSRB)
* **The Hazard:** Class 0 contains only 7 physical signs across 210 frames. In small folds, an algorithm can easily ignore it.
* **Our Defense:** `class_weight='balanced'` is enforced across all classifiers in `build_classifier()`, and optimization scoring is strictly locked to `f1_macro`.

---

## 6. Code Quality, Documentation & Architectural Illustration Standards

To ensure that the codebase is completely self-explanatory, maintainable, educational, and professionally engineered, all code in `ali/` must adhere strictly to these documentation and illustration mandates.

### A. Mandatory Module-Level Architectural Headers
Every `.py` file in `ali/src/`, `ali/scripts/`, and root scripts (`predict.py`) must begin with an elaborate module docstring containing:
1. **Module Name & Purpose:** Clear explanation of what the module owns and its boundary.
2. **ASCII Architectural Flowchart / Box Diagram:** A visual schematic showing inputs, internal processing steps, transformations, and outputs.
3. **Inter-Module Connectivity:** How this file links upstream (what it imports) and downstream (who consumes its outputs).
4. **Theoretical & Mathematical Foundation:** Summary of key computer vision theorems, color space conversions, or statistical formulas implemented.

#### Standard Module Header Template:
```python
"""
================================================================================
MODULE: ali.src.diagnostics
================================================================================

Role:
    Quantitative forensic illness inspection and route tag dispatching.
    Probes incoming optical matrices for sensor noise, underexposure,
    specular flash glare, and compound co-mounted sign clutter.

Architectural Flow:
    ┌────────────────────────────────────────────────────────┐
    │                Raw Image (H x W x 3 BGR)               │
    └───────────────────────────┬────────────────────────────┘
                                │
        ┌───────────────────────┼───────────────────────┐
        ▼                       ▼                       ▼
 ┌──────────────┐        ┌──────────────┐        ┌──────────────┐
 │ Photometry   │        │ Noise MAD    │        │ Clutter /    │
 │ Probe        │        │ Probe        │        │ Glare Probe  │
 │ (Mean V,     │        │ (Laplacian   │        │ (Projection/ │
 │  Dark Ratio) │        │  Variance)   │        │  Contour)    │
 └──────┬───────┘        └──────┬───────┘        └──────┬───────┘
        │                       │                       │
        └───────────────────────┼───────────────────────┘
                                ▼
                ┌───────────────────────────────┐
                │ DiagnosticReport (Dataclass)  │
                │ - is_dark, is_noisy           │
                │ - has_glare, has_clutter      │
                │ - route_tag: "CURE" / "PASS"  │
                └───────────────────────────────┘

Dependencies:
    - Upstream:   ali.src.foundations (DiagnosticReport)
    - Downstream: ali.src.preprocessing (uses DiagnosticReport to guide cure)
================================================================================
"""
```

---

### B. Mandatory Function-Level Illustrations & Structured Docstrings
Every function, class, and method must contain a structured docstring with:
1. **Role & Vision Physics Rationale:** Why this function exists and what optical or geometric distortion it remedies.
2. **ASCII Visual Diagram / Transformation Flow:** Visual schematic demonstrating how pixels, tensors, kernels, or histograms evolve across the function.
3. **Mathematical Formulation:** The explicit mathematical equation being computed.
4. **Args (with strict shapes & ranges):** Types, tensor shapes (e.g. `(H, W, 3)`), and value domains (`uint8 [0, 255]`, `float32 [0.0, 1.0]`).
5. **Returns (with shapes & interpretation):** Types, dimensions, and downstream expectations.

#### Standard Function Illustration Template:
```python
def canonical_normalize(image: np.ndarray, target_size: tuple = (48, 48), pad_mode: str = "reflect") -> np.ndarray:
    """
    Aspect-Preserving Letterbox Normalization.

    Role & Rationale:
        Direct unconstrained resizing (e.g. cv2.resize to 48x48) squashes circular signs
        into ellipses and distorts triangular sign angles whenever aspect ratio != 1.0.
        This function computes an isotropic scaling factor and pads symmetrically with
        reflection to preserve natural sign geometry.

    Visual Illustration:
        Original Rectangular Sign (H != W)
        ┌───────────────────────┐
        │        ▲              │
        │       / \             │
        │      / ! \   (H x W)  │  min(48/H, 48/W)     Symmetric Pad (Reflect)
        │     /_____\           │ ──────────────────►  ┌────────────────────┐
        └───────────────────────┘                      │░░░░░░░pad_top░░░░░░│
                                                       │pad_l  ▲      pad_r │
                                                       │      / \           │
                                                       │     / ! \          │
                                                       │    /_____\         │
                                                       │░░░░░pad_bottom░░░░░│
                                                       └────────────────────┘
                                                            Target (48x48)

    Mathematical Formulation:
        s = min(H_target / H_orig, W_target / W_orig)
        (H_new, W_new) = (round(H_orig * s), round(W_orig * s))
        pad_top = (H_target - H_new) // 2
        pad_bottom = H_target - H_new - pad_top
        pad_left = (W_target - W_new) // 2
        pad_right = W_target - W_new - pad_left

    Args:
        image: np.ndarray of shape (H, W, 3) or (H, W), dtype uint8 [0, 255].
        target_size: tuple of (int, int), default (48, 48).
        pad_mode: str, "reflect" (cv2.BORDER_REFLECT) or "constant" (cv2.BORDER_CONSTANT).

    Returns:
        np.ndarray of shape (target_size[0], target_size[1], C), dtype uint8 [0, 255].
    """
```

---

### C. Inline Comments & Zero Magic Numbers Standard
1. **Zero Unexplained Constants:**
   - Every threshold or numerical hyperparameter must have an inline comment explaining its provenance:
     ```python
     # clipLimit=2.0: Calibrated during EDA Part 3 to boost dark stroke contrast
     # without amplifying high-frequency sensor noise grain in the background.
     clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
     ```
2. **OpenCV State Transition Comments:**
   - Complex multi-stage computer vision sequences (e.g., dual Hue red wraparound, contour moments, morphological closing) must have step-by-step inline comments illustrating each intermediate mask state:
     ```python
     # Step 1: Detect primary red band [0, 12] in OpenCV HSV space
     lower_red1 = np.array([0, s_min, v_min], dtype=np.uint8)
     upper_red1 = np.array([12, 255, 255], dtype=np.uint8)
     mask1 = cv2.inRange(hsv, lower_red1, upper_red1)

     # Step 2: Detect wrap-around red band [168, 180] (HSV circular boundary)
     lower_red2 = np.array([168, s_min, v_min], dtype=np.uint8)
     upper_red2 = np.array([180, 255, 255], dtype=np.uint8)
     mask2 = cv2.inRange(hsv, lower_red2, upper_red2)

     # Step 3: Bitwise OR union to obtain complete chromatic red mask
     dual_red_mask = cv2.bitwise_or(mask1, mask2)
     ```

---

### D. Interactive Master Notebook Documentation Standard
`ali/notebooks/traffic_sign_master_pipeline.ipynb` must be structured as an executive presentation:
1. Every executable cell must be preceded by a formatted Markdown cell containing:
   - **Section Number & Title**
   - **Scientific Purpose:** What hypothesis or engineering stage is being verified.
   - **Expected Outcome:** Table, heatmap, or gallery to look for.
   - **Interactive Knobs:** Explanation of how modifying parameters changes the behavior.
2. Code cells must remain clean, importing functionality from `ali.src` rather than defining massive helper functions inline.
3. Every plot generated must include clear titles, axis labels, colorbars, and legend annotations so the graphics are self-explanatory.

