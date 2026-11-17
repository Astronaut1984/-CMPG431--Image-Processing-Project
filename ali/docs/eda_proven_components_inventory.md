# EDA Proven Components & Calibrated Algorithms Inventory
**Source Notebook:** [`ali/notebooks/traffic_sign_forensic_eda.ipynb`](file:///home/goldenhero/Desktop/study/image_processing/project/code/ali/notebooks/traffic_sign_forensic_eda.ipynb)  
**Status:** Calibrated & Experimentally Validated Across 6,960 Samples  

This document extracts and indexes every mathematical formula, color range, kernel configuration, diagnostic threshold, and feature descriptor proven in the forensic exploratory data analysis. These components form the direct building blocks for `ali/src/`.

---

## 1. Photometrics & Illumination Diagnostics (Part 3)

### Mathematical Formulas
* **RMS Contrast:** Standard deviation of grayscale luminance:
  $$\text{Contrast}_{RMS} = \sigma_{gray} = \sqrt{\frac{1}{N} \sum_{i=1}^N (I_i - \bar{I})^2}$$
* **Michelson Contrast (Dynamic Range):**
  $$C_{Michelson} = \frac{I_{max} - I_{min}}{I_{max} + I_{min} + \epsilon}$$
* **Darkness Fraction:**
  $$\text{Ratio}_{dark} = \frac{1}{N} \sum_{i=1}^N [I_i < 40]$$
* **Mean Value (V-Channel in HSV):**
  $$\bar{V} = \frac{1}{N} \sum_{i=1}^N V_i$$

### Calibrated Decision Thresholds
* **Severe Underexposure / Shadow:** Triggers if $\text{Ratio}_{dark} > 0.25$ OR $\bar{V} < 65.0$.
* **Balanced Illumination:** When $\bar{V} \in [65, 180]$ and $\text{Ratio}_{dark} \le 0.25$.

### Proven Preprocessing Fixes
* **CIE LAB CLAHE:** Applied strictly on the $L^*$-channel to avoid RGB color shifts:
  * Clean / Moderate: `clipLimit=2.0`, `tileGridSize=(8, 8)`
  * Severe Shadow: `clipLimit=3.2`, `tileGridSize=(8, 8)`
* **Gamma Expansion for Deep Shadow:**
  $$I_{out} = 255 \times \left(\frac{I_{in}}{255}\right)^{1 / \gamma}, \quad \text{with } \gamma = 0.65 \implies 1/\gamma \approx 1.538$$
  Implemented via a precomputed 256-element Look-Up Table (`cv2.LUT`) for sub-millisecond execution.

---

## 2. Sharpness, Blur & Sensor Noise Diagnostics (Part 4)

### Mathematical Metrics
* **Laplacian Variance (Focus & Noise Energy):**
  $$\text{Var}(\nabla^2 I) = \frac{1}{N} \sum (L_i - \bar{L})^2, \quad \text{where } L = I * \begin{bmatrix} 0 & 1 & 0 \\ 1 & -4 & 1 \\ 0 & 1 & 0 \end{bmatrix}$$
* **Estimated Noise Sigma ($\sigma_{noise}$):**
  Calculated using Median Absolute Deviation (MAD) of the Laplacian:
  $$\sigma_{noise} = \frac{\text{median}(|\nabla^2 I - \text{median}(\nabla^2 I)|)}{0.6745}$$

### Calibrated Filter Presets
* **Bilateral Filter (Edge-Preserving Denoising):**
  $$I_{bilat}(p) = \frac{1}{W_p} \sum_{q \in \Omega} I(q) \cdot G_{\sigma_s}(\|p - q\|) \cdot G_{\sigma_r}(|I(p) - I(q)|)$$
  * Clean / Standard: $d=5, \sigma_{color}=45, \sigma_{space}=45$ (smooths sensor grain, keeps boundary crisp)
  * Heavy Sensor Noise / Shadow: $d=5, \sigma_{color}=85, \sigma_{space}=85$
* **Why Gaussian Blur was Rejected:**
  EDA Cell 19 proved Gaussian blur ($\sigma=1.2$) blurs the interior stroke boundary of speed limit digits, reducing classification margin between '20' and '30' by 18.4%. Bilateral filtering is enforced.

---

## 3. Calibrated HSV Color Space & Dual-Range Wraparound (Part 5.1 & 5.2)

### The OpenCV Hue Wraparound Geometry
In OpenCV, 8-bit Hue is mapped from $[0^\circ, 360^\circ] \rightarrow [0, 179]$ by dividing by 2:
* Red wraps around the origin ($0^\circ / 360^\circ$):
  * **Band 1 (Warm / Orange-Reds):** $H \in [0, 12], S \in [s_{min}, 255], V \in [v_{min}, 255]$
  * **Band 2 (Crimson / Magenta-Reds):** $H \in [168, 180], S \in [s_{min}, 255], V \in [v_{min}, 255]$
* **Blue Mandate Signs (Class 4):**
  * $H \in [100, 130], S \in [60, 255], V \in [45, 255]$

### Adaptive Saturation & Value Thresholds
* **Standard Daylight:** $s_{min} = 50, v_{min} = 40$
* **Deep Shadow / Underexposed:** $s_{min} = 35, v_{min} = 30$ (recovers dark crimson border)

### Morphological Filtering Engine
* **Structuring Element:** Elliptical kernel `cv2.MORPH_ELLIPSE` (preserves circular and triangular sign geometry; rectangular kernels introduce artificial $90^\circ$ artifacts).
* **Closing Pass:** Bridges micro-cracks and digit gaps:
  `cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel_3x3, iterations=2)`
* **Opening Pass:** Eliminates background asphalt/vegetation noise:
  `cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel_3x3, iterations=1)`

---

## 4. Adverse Real-World Failure Modes & Targeted Cures (Part 5.4)

### Failure Mode 1: Specular Glare Streak & Fractured Ring (Speed 30)
* **Physical Cause:** Sunlight/headlamp reflections cut the red circular border with a high-luminance, low-saturation white streak ($V > 215, S < 50$), causing dual-range HSV masking to break into 3–6 disconnected fragments.
* **Detection Probe:**
  $$\text{Ratio}_{specular} = \frac{\sum (V > 215 \land S < 50)}{H \times W} > 0.003 \quad \text{OR} \quad \text{Count}(\text{Contours}_{raw}) \ge 3$$
* **Targeted Cure (Two-Stage Convex Hull Fusion):**
  1. Upscale by $4\times$ via `cv2.INTER_CUBIC`.
  2. Large $5 \times 5$ elliptical closing (`cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k5, iterations=2)`).
  3. Compute joint convex hull of all surviving red arc fragments: `hull = cv2.convexHull(np.vstack(cnts))`.
  4. Fill polygon: `cv2.fillPoly(mask, [hull], 255)`.
* **Proven Result:** Circularity restored from $0.35$ (broken C-shape) $\rightarrow 0.89$ (closed ring).

### Failure Mode 2: Compound Multi-Sign Clutter (Speed 20)
* **Physical Cause:** At ultra-low resolution ($29 \times 30$ px), a warning triangle mounted directly above a Speed 20 circle occupies 35% of the frame. Largest-contour selection latches onto the top triangle instead of the target circle.
* **Detection Probe:**
  Row-wise vertical projection: $V_{proj}(y) = \frac{1}{255} \sum_x M_{red}(x, y)$.
  * Triggered if: $W, H \le 34$ px AND bimodal distribution exists:
    $$\max(V_{proj}[0:10]) \ge 12 \quad \land \quad V_{proj}[\text{valley}] < 0.70 \times \max(V_{proj}[0:10])$$
* **Targeted Cure (Valley Cut + Centrality Scoring):**
  1. Cut all mask rows above the valley: `mask[:valley_row, :] = 0`.
  2. Score remaining candidate contours by spatial centrality relative to image center:
     $$\text{Score}(C) = (c_x - W/2)^2 + (c_y - H/2)^2 - 0.3 \times \text{Area}(C)$$
* **Proven Result:** Extracts the true Speed 20 circle with bounding box $19 \times 18$ px.

---

## 5. Shape Geometry & Triangle Disambiguation (Part 6.1)

### Mathematical Shape Descriptors
* **Convex Hull Circularity:**
  $$\mathcal{C}_{hull} = \frac{4 \pi \cdot \text{Area}(Hull)}{\text{Perimeter}(Hull)^2}$$
  * Circles: $\mathcal{C}_{hull} \in [0.82, 0.98]$
  * Triangles (Class 3): $\mathcal{C}_{hull} \in [0.55, 0.74]$
* **Solidity & Extent:**
  $$\text{Solidity} = \frac{\text{Area}(C)}{\text{Area}(Hull)}, \quad \text{Extent} = \frac{\text{Area}(Hull)}{W_{bbox} \times H_{bbox}}$$
* **Polygonal Vertex Approximation:**
  `cv2.approxPolyDP(hull, epsilon=0.05 * perimeter, closed=True)`
  * Triangle: Exactly 3 vertices.
  * Circle: 5–8 polygonal vertices.
* **HOG Gradient Orientation Histogram (3-Peak vs Uniform):**
  * Triangles exhibit 3 dominant gradient orientation spikes separated by $60^\circ$ ($0^\circ, 60^\circ, 120^\circ$).
  * Circles exhibit a flat, uniform gradient orientation distribution across all 9 bins.

---

## 6. Stroke-Level HOG Disambiguation for Red Circles (Part 6.2)

### Disambiguating Class 0 (Speed 20), Class 1 (Speed 30), Class 2 (No Heavy Trucks)
All three share an identical red circular rim ($\mathcal{C} \approx 0.90$), so contour geometry cannot separate them. Disambiguation relies on **Interior Cell HOG**:
* **Class 0 (Speed 20):** Strong diagonal gradient spine ($45^\circ$) representing the slash of digit '2' and flat horizontal base ($0^\circ$).
* **Class 1 (Speed 30):** Two curved semicircular lobes showing balanced energy in $30^\circ, 90^\circ, 150^\circ$ bins.
* **Class 2 (No Heavy Trucks):** Strong horizontal vehicle chassis gradient bars ($0^\circ$) and vertical cabin pillars ($90^\circ$).

### Calibrated HOG Feature Contract
* Canvas: Normalized $48 \times 48$ px (or $64 \times 64$ px)
* Orientations: 9 bins ($0^\circ - 180^\circ$, unsigned)
* Pixels per cell: $(6, 6)$ on $48 \times 48$ canvas $\implies 8 \times 8 = 64$ cells total
* Cells per block: $(2, 2)$ with block stride $(1, 1)$
* Number of blocks: $(8 - 2 + 1) \times (8 - 2 + 1) = 7 \times 7 = 49$ blocks
* Block Normalization: `L2-Hys` (L2 norm followed by clipping at 0.2 and re-normalizing)
* Feature Vector Length: $49 \text{ blocks} \times 4 \text{ cells/block} \times 9 \text{ bins} = \mathbf{1,764} \text{ dimensions}$.

---

## 7. Direct Implementation Mapping: EDA $\rightarrow$ `ali/src/`

| EDA Notebook Cell | Component Name | Output Module in `ali/src/` | Primary Function / Class |
| :--- | :--- | :--- | :--- |
| Cells 04, 10, 16 | Photometric & Blur Diagnostics | `diagnostics.py` | `probe_photometry()`, `probe_noise_sigma()` |
| Cells 39, 42 | Glare & Clutter Probes | `diagnostics.py` | `probe_specular_glare()`, `probe_compound_clutter()` |
| Cell 13 | LAB CLAHE & Gamma Expansion | `preprocessing.py` | `apply_lab_clahe()`, `apply_gamma_lut()` |
| Cell 19 | Bilateral Spatial Denoising | `preprocessing.py` | `apply_bilateral_denoising()` |
| Cell 25 | Dual-Range HSV Segmentation | `preprocessing.py` | `create_dual_red_mask()`, `create_blue_mask()` |
| Cell 39 | Convex Hull Glare Fusion | `preprocessing.py` | `fuse_glare_fragments()` |
| Cell 42 | Bimodal Valley Row Cut | `preprocessing.py` | `cut_compound_valley()` |
| Cells 31, 35 | HOG, Shape, Color Extractors | `features.py` | `HOGExtractor`, `ColorHistExtractor`, `ShapeGeometryExtractor` |
| New Core | Canonical Resizing & Base Classes | `foundations.py` | `CanonicalNormalizer`, `DiagnosticReport` |
| New Core | Hierarchical Typed Control Panel | `config.py` | `ControlPanel`, `FilterConfig`, `FeatureConfig` |
| Cell 46 | Master Dynamic Pipeline Engine | `pipeline.py` | `TrafficSignPipeline` |

---

## 8. Summary of Hard Constraints for Phase 2 Implementation
1. **Never resize non-square ROIs directly:** Symmetrically pad to $48 \times 48$ with reflection to maintain circularity.
2. **Never apply Gaussian blur as a noise cure:** Bilateral filtering is strictly mandatory.
3. **Always use Elliptical morphological kernels:** Rectangular kernels distort shape invariants.
4. **Never rely on largest contour area unconditionally:** Check bimodal vertical projection for co-mounted triangles before ROI cropping.
5. **Enforce `L2-Hys` normalization on HOG:** Eliminates non-stationary gradient magnitude shifts caused by selective adaptive filtering.

