<div align="center">

<img src="./assets/banner.svg" width="100%" alt="TRAFFIC SIGN RECOGNITION (M2)"/>

<a href="https://github.com/Astronaut1984/-CMPG431--Image-Processing-Project">
<img src="https://readme-typing-svg.demolab.com?font=JetBrains+Mono&weight=600&size=20&pause=1100&color=34D399&center=true&vCenter=true&width=880&height=36&lines=1st+Place+%2F+16+Teams+%7C+CMPG431+Image+Processing+%40+Cairo+University;99.93%25+Held-Out+Accuracy+%7C+98.08%25+F1+under+Heavy+Damage;CPU-Only+%7E5+ms%2Fimage+%7C+HOG+%2B+Redness+Map+%2B+LBP+%2B+Digit+Ensemble" alt="Typing animation"/>
</a>

<br/>

<img src="https://img.shields.io/badge/Rank-1st%20Place%20(1%2F16)-F59E0B?style=for-the-badge" alt="1st Place"/>
<img src="https://img.shields.io/badge/Python-3.13%20CPU--Only-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python"/>
<img src="https://img.shields.io/badge/OpenCV-Classical%20IP-5C3EE8?style=for-the-badge&logo=opencv&logoColor=white" alt="OpenCV"/>
<img src="https://img.shields.io/badge/Scikit--Learn-SVM%20%7C%20QDA%20%7C%20MLP-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white" alt="Scikit-Learn"/>

<br/>

<table align="center">
<tr>
<td align="center"><h2>1st / 16</h2><sub>Course Ranking<br/>Cairo University</sub></td>
<td align="center"><h2>99.93%</h2><sub>Held-Out Test<br/>1 Mistake / 1,410</sub></td>
<td align="center"><h2>99.91%</h2><sub>Clean Outside Test<br/>2 Mistakes / 2,250</sub></td>
<td align="center"><h2>98.13%</h2><sub>Heavy Damage Test<br/>4,500 Damaged Photos</sub></td>
<td align="center"><h2>~5 ms</h2><sub>Per Image Latency<br/>Laptop CPU Only</sub></td>
</tr>
</table>

<br/>

**[Overview](#overview) · [Pipeline Architecture](#architecture) · [Visual Stages & Damage](#visuals) · [Benchmark Results](#results) · [Quick Start](#quickstart) · [Dataset & Training](#training) · [Repository Structure](#structure) · [Team](#team)**

<br/>

<img src="./assets/traffic-sign-pipeline-sim.svg" width="100%" alt="Traffic Sign Recognition Model M2 Two-Stage Pipeline Animation"/>

</div>

---

<a id="overview"></a>
## Overview

A fast, CPU-only **classical image processing + classical machine learning** traffic-sign recognition pipeline built for **CMPG431 (Introduction to Image Processing)** at Cairo University — achieving **1st Place out of 16 teams**.

Model **M2** classifies **7 traffic sign classes** (extended in Phase 2 on 12 Dec 2026) under severe real-world and synthetic degradation (occluding polygons, glare, blur, darkness, off-center crops, and rain) using **zero deep CNNs** — combining handcrafted features (`HOG`, redness-map `HOG`, `LBP`, PCA), an RBF SVM stage-1 classifier, and a dedicated 4-reader + logistic-judge digit disambiguation ensemble for the hardest pair (**Speed 20 vs. Speed 30**).

### Supported Classes (7 Signs)

| ID | Sign Class | Phase |
| :---: | :--- | :---: |
| `0` | Speed Limit 20 | Phase 1 |
| `1` | Speed Limit 30 | Phase 1 |
| `2` | No Heavy Trucks | Phase 1 |
| `3` | Priority at Intersection | Phase 1 |
| `4` | Go Straight | Phase 1 |
| `5` | Stop | Phase 2 Extension |
| `6` | Uneven Road | Phase 2 Extension |

---

<a id="architecture"></a>
## Two-Stage Pipeline Architecture (Model M2)

<div align="center">
<img src="./assets/fig1-pipeline.png" width="88%" alt="Complete Two-Stage Model M2 Traffic Sign Recognition Pipeline Flowchart"/>
<br/>
<sub><i><b>Figure 1</b> (<a href="./report.pdf">Technical Report</a>): Complete Model M2 architecture — Stage 1 (4,544 classical features → PCA 192 → RBF SVM) routes ambiguous Speed 20/30 predictions into Stage 2's 4-reader + Logistic Judge ensemble.</i></sub>
</div>

<br/>

### Stage 1 & Stage 2 Technical Breakdown

| Stage | Input & Preprocessing | Handcrafted Features | Classifier / Fusion |
| :--- | :--- | :--- | :--- |
| **Stage 1 (7 Classes)** | `15%` border crop → `48×48` equalized grey + brightness-normalized redness map `(R − max(G,B)) / (R+G+B)` | Signed Grey HOG (`1,800`) + Signed Redness HOG (`1,800`) + Uniform LBP (`944`) = **`4,544` dims → PCA(`192`)** | **RBF SVM** (`C = 10`, balanced weights) |
| **Stage 2 (Speed 20 vs 30)** | `15%` crop → `64×64` grey → **`13×13` Black-Hat** dark strokes → `"0"` ring template alignment → **`24×32` left digit** | Digit band HOG (`4,260`) + aligned left-digit descriptors (`7,824` dims) + `12×16` tile templates | **4 Readers** (Digit SVM `PCA 96`, QDA `PCA 32`, MLP `32u`, 12-Tile Templates) + Stage-1 margin → **Logistic Judge** (capped `±9.21`; weights: MLP `+1.50`, SVM `+1.42`, S1 `+1.16`, QDA `+1.08`, Templates `+0.47`) |

---

<a id="visuals"></a>
## Visual Pipeline & Damage-Handling Gallery (`report.pdf`)

#### 1. Real Dataset Defects Across Classes
<div align="center">
<img src="./assets/fig2-dataset-defects.png" width="95%" alt="Real training samples showing polygon occluders, heavy glare, rain streaks, and darkness"/>
<br/>
<sub><i><b>Figure 2:</b> Real course training signs illustrating the target defects — occluders, glare, rain streaks, and low-light darkness.</i></sub>
</div>

<br/>

#### 2. Stage 1 Preprocessing Under Heavy Glare
<div align="center">
<img src="./assets/fig3-stage1-preprocessing.png" width="95%" alt="Stage 1 preprocessing on a glared Speed 30 sign: crop, grey, histogram equalization, and redness map"/>
<br/>
<sub><i><b>Figure 3:</b> Even under severe glare, histogram equalization and the brightness-normalized redness map cleanly isolate the sign rim and digits.</i></sub>
</div>

<br/>

#### 3. Stage 2 Black-Hat Stroke Extraction & Left-Digit Alignment (`24×32`)
<div align="center">
<img src="./assets/fig4-stage2-blackhat-digit.png" width="92%" alt="Stage 2 black-hat dark-stroke extraction and 24x32 aligned left digit on Speed 20 and damaged Speed 30"/>
<br/>
<sub><i><b>Figure 4:</b> Finding the shared <code>"0"</code> ring and applying a <code>13×13</code> Black-Hat filter cuts out an aligned <code>24×32</code> left digit (<code>"2"</code> vs <code>"3"</code>) even on dark, occluded Speed 30 signs.</i></sub>
</div>

<br/>

#### 4. Damage-Aware Training Copies & Minority-Class Balancing
Because defect removal (denoising/inpainting) actually increased error rates by smearing thin digit strokes, Model M2 builds robustness directly through **damage-aware training augmentation**:
1. **Multi-crop jitter:** Additional `12%` and `18%` border crops alongside the `15%` baseline.
2. **Synthetic defects:** Uneven lighting, glare blobs, blur, noise, darkness, hard glare, low resolution, and rain streaks.
3. **TA-style damage pool (`ta_damage_pool.json.gz`):** Measured occlusion polygons, glare discs, and rain modeled from the course's hidden test distribution.
4. **Speed 20 imbalance balancing:** `10×` jittered copies + `2×` TA-damaged copies to compensate for only 7 physical Speed 20 signs.

<div align="center">
<img src="./assets/fig5-training-copies.png" width="95%" alt="Training augmentation copies for Speed 30 defects and Speed 20 jitter plus damage"/>
<br/>
<sub><i><b>Figure 5:</b> Synthetic defects, course-style extreme polygon occluders, and Speed 20 jitter copies used strictly during training.</i></sub>
</div>

<details>
<summary><b>Appendix (Figure 6): Complete Catalog of All Synthetic &amp; TA-Style Damage Types</b></summary>

<br/>
<div align="center">
<img src="./assets/fig6-all-damages.png" width="88%" alt="Complete appendix sheet of every training damage type and crop ratio"/>
</div>

</details>

---

<a id="results"></a>
## Benchmark Results

M2 was selected out of **11 candidate pipelines** evaluated across sign-grouped cross-validation splits (ensuring frames of the same physical sign never leak between train and test) and unseen GTSRB outside tests:

<div align="center">
<img src="./assets/confusion-matrix-phase2.svg" width="96%" alt="Model M2 7-Class 5-Fold Sign-Grouped CV Confusion Matrix from results/train_holdout_cv.json"/>
</div>

<br/>

| Evaluation Suite | Photos | Accuracy | Mistakes | Weighted F1 |
| :--- | :---: | :---: | :---: | :---: |
| **5-Fold Sign-Grouped CV (Phase 1, 5 Classes)** | 5,550 | **99.66%** | 19 | **0.9966** |
| **5-Fold Sign-Grouped CV (Phase 2, 7 Classes · 3 Seeds)** | 6,480 | **99.63%** | 24 | **0.9963** |
| **Held-Out Test Set (Phase 1 · 47 unseen signs)** | 1,410 | **99.93%** | 1 | **0.9993** |
| **Held-Out Test Set (Phase 2 · 55 unseen signs, best seed)** | 1,650 | **99.88%** | 2 | **0.9988** |
| **Outside Test — Clean** *(official GTSRB test)* | 2,250 | **99.91%** | 2 | **0.9991** |
| **Outside Test — Damaged** *(1 TA-style damage/photo)* | 2,250 | **99.33%** | 15 | **0.9934** |
| **Outside Test — Heavy Phase-0 Damage** | 4,500 | **98.13%** | 84 | **0.9808** |
| **Phase 2 Unseen GTSRB: Stop / Uneven Road** | 240 / 120 | **100% / 95.8%** | 0 / 5 | `238/240` &amp; `112/120` damaged |

> [!TIP]
> Compared to our earlier Phase 0 submission (**Pipeline F**, `97.10%` F1 under heavy damage, 123 mistakes), **Model M2** cut heavy-damage errors by **31.7%** (123 -> 84 mistakes, `98.08%` weighted F1) while staying at **~5 ms/photo** on CPU.

---

<a id="quickstart"></a>
## Quick Start (Inference & Self-Test)

`predict.py` requires **no GPU, no internet access, and no `data/` folder** — the trained `model.joblib` (~13 MB, trained on 10,810 photos across all 7 classes) ships directly in the repo.

```bash
# 1. Install dependencies (Python 3.13, CPU only)
pip install -r requirements.txt

# 2. Run inference on any folder of .png images (non-.png files are ignored)
python predict.py --input-dir <folder_of_pngs> --output-csv predictions.csv

# 3. Run the automated submission self-test (25 outside-test images + determinism check)
python check_submission.py
```

- **Output format:** `file_name,class` (one row per `.png`)
- **Speed:** `< 1 s` model load time; `~5 ms` per image (~11 s for 2,250 images on a laptop CPU)

---

<a id="training"></a>
## Dataset & Reproducing Training

<details>
<summary><b>Download data &amp; retrain commands</b></summary>

<br/>

1. Download the team's `images` folder from [Google Drive](https://drive.google.com/drive/folders/1EwUIqaFRrGDa415ywG5klnJbd9ywT7Gg?usp=sharing), unzip it at the repo root, and rename it to `data/`:
   - `data/training_set/` — 6,960 labelled Phase 1 photos (classes `0..4`)
   - `data/phase2_set/` — 1,170 Phase 2 photos (780 Stop, 390 Uneven Road)
   - `data/outside_tests/clean/` — 2,250 GTSRB test photos (`0..4`) + 430 Phase 2 clean external photos (390 GTSRB + 40 DFG)

2. Run training or evaluation:

```bash
# Rebuild shipped model.joblib on all 10,810 images (~4 min)
python train_external.py --data data/training_set --extra data/outside_tests/clean --more data/phase2_set

# Train on course training set + Phase 2 only (~3 min)
python train.py --data data/training_set --extra-data data/phase2_set --all

# Run deterministic seed-42 5-fold + 20% holdout check (~7 min, writes results/train_holdout_cv.json)
python train.py --data data/training_set --extra-data data/phase2_set
```

</details>

---

<a id="structure"></a>
## Repository Structure

```text
-CMPG431--Image-Processing-Project/
├── predict.py                      # Autograder CLI entry point (loads model.joblib -> CSV)
├── model.joblib                    # Trained Model M2 (~13 MB, 7 classes, 10,810 training images)
├── train.py                        # 5-fold sign-grouped CV + holdout evaluation & --all training
├── train_external.py               # Rebuilds shipped model.joblib with external clean test data
├── check_submission.py             # Submission validator (CSV schema, determinism, accuracy on samples/)
├── pipeline/                       # Modular pipeline package
│   ├── config.py                   # Labels, crop ratios, hyperparameters
│   ├── images.py                   # Loading, border cropping, redness map extraction
│   ├── features.py                 # Stage-1 HOG/LBP + aligned left-digit feature extractors
│   ├── m2.py                       # Stage-1 RBF SVM + 4 digit readers + logistic judge
│   ├── classifier.py               # Tile-trimmed digit templates & Pipeline F baseline
│   ├── augment.py & ta_damage.py   # Synthetic defects & TA damage pool generator
│   └── data.py & training.py       # Sign-grouped splitting & dataset preparation
├── pipeline_explained.ipynb        # Step-by-step visual walkthrough of every stage
├── results/train_holdout_cv.json   # Stored seed-42 fold & holdout evaluation metrics
├── samples/                        # 25 outside-test PNGs + expected.csv for self-testing
└── report.pdf                      # Full technical report
```

> [!NOTE]
> Earlier experimental pipelines, team comparisons, and raw ablation logs are preserved on the `archive` branch.

---

<a id="team"></a>
## Team (Team 16 · 1st Place / 16)

<div align="center">
<table>
<tr>
<td align="center"><a href="https://github.com/Ali-Tharwat8"><img src="https://github.com/Ali-Tharwat8.png?size=96" width="64" height="64" alt="Ali Tharwat"/><br/><sub><b>Ali Tharwat</b></sub></a><br/><sub><code>@Ali-Tharwat8</code></sub></td>
<td align="center"><a href="https://github.com/Abdallah-Tarek-prog"><img src="https://github.com/Abdallah-Tarek-prog.png?size=96" width="64" height="64" alt="Abdallah Tarek"/><br/><sub><b>Abdallah Tarek</b></sub></a><br/><sub><code>@Abdallah-Tarek-prog</code></sub></td>
<td align="center"><a href="https://github.com/Astronaut1984"><img src="https://github.com/Astronaut1984.png?size=96" width="64" height="64" alt="George Bahij"/><br/><sub><b>George Bahij</b></sub></a><br/><sub><code>@Astronaut1984</code></sub></td>
<td align="center"><a href="https://github.com/Marwan878"><img src="https://github.com/Marwan878.png?size=96" width="64" height="64" alt="Marwan Mohammed"/><br/><sub><b>Marwan Mohammed</b></sub></a><br/><sub><code>@Marwan878</code></sub></td>
</tr>
</table>
</div>

---

<div align="center">
<sub>CMPG431 Introduction to Image Processing · Faculty of Engineering, Cairo University (Fall 2026) · Ranked 1st / 16</sub>
</div>
