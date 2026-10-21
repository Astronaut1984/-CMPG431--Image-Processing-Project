# Traffic Sign Recognition: Abdallah's Pipeline

**Result:** weighted F1 **0.9939** on honest, track-grouped cross-validation. That's about **43 mistakes out of 6,960 images**, averaged over 3 different splits.
- It uses only classical image processing (crop, histogram equalisation, a colour map, HOG, LBP) and classical ML (SVMs with PCA).
- The final model file is **9.8 MB** and takes **about 2 ms per image** on a CPU.
- About 130 variations were tested to get here. They're all listed in [section 7](#7-everything-we-tried-experiment-log).

![pipeline](img/pipeline.svg)

---

## 1. The problem in one look

| Label | Sign | Training images | Physical signs ("tracks") |
| :---: | --- | ---: | ---: |
| 0 | Speed limit 20 | 210 | **7** |
| 1 | Speed limit 30 | 2,220 | 74 |
| 2 | No heavy trucks | 2,010 | 67 |
| 3 | Priority at intersection | 1,320 | 44 |
| 4 | Go straight | 1,200 | 40 |

- The images come from the public **GTSRB** dataset. A file like `00001_00012_00007.png` means sign type 1, track 12, frame 7.
- **Each track is one real sign filmed 30 times** as the car drives past, so frames of one track are near-duplicates.
- Sizes range from 25 to 216 px. The sign fills the image except for a margin of about 10%.
- **The hard part is Speed 20 vs Speed 30.** Only the left digit differs, and Speed 20 has just 7 real signs to learn from.
- The score is **weighted F1**: each class's F1, weighted by how many test images that class has.

$$F1_c = \frac{2\,P_c R_c}{P_c + R_c}, \qquad \text{weighted }F1 = \sum_c \frac{n_c}{N}\,F1_c$$

---

## 2. How we measure: split by track, never by image

![grouped cv](img/grouped_cv.svg)

- With a random image split, frame 7 can sit in validation while its twins (frames 6 and 8) sit in training. The model then looks better than it is.
- So every number here uses **`StratifiedGroupKFold`**: 5 folds, grouped by track and stratified by class.
  - Final candidates are repeated with **3 different shuffles**. A change is accepted only if it **helps on every shuffle**.
- Augmented copies are made **only from training-fold images**, so no validation image is ever seen in training.
- **Stress test:** every validation image is also scored after one fake defect: glare, occlusion, blur, noise, darkness or uneven light. The brief says the hidden test set contains such defects.
- Caveat: about 130 variants were compared on these same images, so the final score is slightly optimistic. Gains smaller than about 0.001 (about 7 images) are treated as ties.

---

## 3. The final pipeline, stage by stage

![regions](img/regions.svg)

### 3.1 Preprocessing
- **Crop a fixed 15% from each edge**, then resize to **48×48** (area interpolation).
  - GTSRB keeps background around the sign, so cutting it lets the sign fill the frame.
- **Global histogram equalisation** of the gray image. It stretches dark or washed-out photos to the full 0–255 range.
- Why not segmentation (finding the sign by colour or shape)? It was tested twice and was **worse both times**: 0.949 vs 0.984, and the ring-aligned digits were also worse. The box jumps between frames, so HOG cells stop lining up. A fixed crop is more stable on this data.

### 3.2 Stage-1 features: shape, colour, texture → 4,544 numbers
1. **Signed HOG on the equalised gray image** (1,800 numbers).
   - HOG = a histogram of edge directions in each 8×8-pixel cell, normalised over 16×16 blocks.
   - *Signed* means 18 direction bins over 0–360°, so a dark-to-light edge differs from a light-to-dark one. That halved "Speed 30 seen as No trucks" mistakes.
2. **Signed HOG on a "redness" map** (1,800 numbers).

$$\text{red}(x,y) = \operatorname{clip}\!\left(3\cdot\frac{R - \max(G,B)}{R+G+B+1},\;0,\;1\right)$$

   - Dividing by the brightness $R+G+B$ makes the map **insensitive to overall brightness**, so a red rim scores about the same in shade and in sun. It does not fix glare, clipped pixels or coloured light.
   - It lights up the red rims (20, 30, trucks and the red-bordered priority triangle) and the red truck symbol. The blue "go straight" sign stays dark.
   - Without it, errors doubled (gray only: 136 vs 68). Other colour spaces (Lab, YCrCb, saturation, a blue map) were all worse.
3. **LBP texture** (Local Binary Patterns, 944 numbers).
   - Each pixel is compared with 8 neighbours 2 px away, which gives an 8-bit pattern.
   - The patterns are counted as 59 "uniform" types in each cell of a 4×4 grid.
   - This captures fine stroke texture, such as digit thickness, that HOG blurs.

### 3.3 Stage-1 classifier
- `StandardScaler` → **PCA to 192 numbers** → **RBF SVM** with `C=10`, `gamma="scale"` and balanced class weights.
- PCA keeps the 192 strongest directions of variation. It doesn't hurt accuracy, and it shrank the model from 47.8 MB to 9.8 MB.
- The RBF SVM won clearly. Logistic regression made 135 errors, k-NN 191, gradient boosting 163, extra trees 208 and a polynomial SVM 73–75, against 68 for the RBF SVM.

### 3.4 Stage 2: Speed 20 vs Speed 30 specialist
- When stage 1 says "20 or 30", a second SVM looks only at the inside of the sign:
  - Zoom the cropped sign to 64×64.
  - Take the **digit band** (rows 20–80%, columns 8–92%) and **equalise** it.
  - Compute HOG (8 px cells) of the **left digit**, the "2" or "3", plus a 24×14 thumbnail of the band.
  - Add fine HOG (4 px cells) and a thumbnail of the **sign centre** ("symbol" features).
- Then `StandardScaler` → PCA 192 → RBF SVM. It predicts **Speed 20 if the SVM score is below $t$**.
  - $t$ is picked by grouped CV on training data only. It came out at $t = -0.05$, which is basically 0.
- These choices cut 20/30 mistakes from 47 to 32 when the step was tested alone.

### 3.5 Training data
- **Speed 20 copies ×10:** small rotation (±8°), scale (0.92–1.08), shift (±4%), gamma (0.6–1.6) and an occasional light blur.
- **One "defect" copy of every image:** glare, occlusion (10–25% of the sign), focus or motion blur, noise, darkness, or a lighting ramp.
  - This doesn't change the clean score, but without it the damaged-image score drops from 0.975 to 0.936.
- **Multi-crop copies:** every image again with a 12% and an 18% crop, so off-centre signs are handled.
- In total there are **29,940 training rows** built from 6,960 images.

![ablation](img/ablation.svg)

---

## 4. Main alternatives and why they lost

| Stage | Alternatives tried | Why the chosen one won |
| --- | --- | --- |
| Locating the sign | colour-blob crop, red-ring ellipse fit | fixed 15% crop is more stable (0.984 vs 0.949) |
| Contrast | none, CLAHE (3 tile sizes), percentile stretch, gamma | global equalisation: fewest errors |
| Noise removal | median, bilateral, Gaussian | all added errors; HOG already averages over cells |
| Colour | Lab, YCrCb, HSV saturation, blue map, colour histograms | redness map: right cue, brightness-independent |
| Shape | HOG 4/6 px cells, 12/18 bins, sizes 32–64 px | 8 px cells at 48 px; signed 18 bins in the final |
| Texture | LBP radius 1/2/3, grids 2/3/4/6, sqrt | LBP radius 2, 4×4 grid (others tie or lose) |
| Classifier | linear SVM, poly SVM, logistic, k-NN, extra trees, boosting | RBF SVM by a wide margin |
| Model size | no PCA, PCA 96/128/384, whitening | PCA 192: same accuracy, 5× smaller |
| Hard pair | 3-class specialist, ring alignment, raw pixels, many band settings | binary specialist on equalised digit + symbol |
| Ensembles | 3-model vote (best combo from screening) | gain unproven and picked from ~3,600 combos; 3× size and time |

---

## 5. Final scores (track-grouped CV, 3 shuffles)

| Pipeline | Weighted F1 per shuffle | Mistakes (mean) | Damaged images (F1) |
| --- | --- | ---: | ---: |
| Before the sweep (P0) | 0.9921 / 0.9919 / 0.9911 | 57.7 | 0.978 |
| **Final (P3)** | **0.9938 / 0.9941 / 0.9937** | **42.7** | **0.983** |

Confusion matrix of the final pipeline, **summed over the 3 shuffles** (each image counted 3 times, rows = true, columns = predicted):

| true \ pred | 0 | 1 | 2 | 3 | 4 | Recall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **0** Speed 20 | 575 | 52 | 3 | 0 | 0 | 91.3% |
| **1** Speed 30 | 43 | 6599 | 18 | 0 | 0 | 99.1% |
| **2** No trucks | 2 | 1 | 6023 | 1 | 3 | 99.9% |
| **3** Priority | 2 | 3 | 0 | 3955 | 0 | 99.9% |
| **4** Straight | 0 | 0 | 0 | 0 | 3600 | 100% |

- Accuracy on damaged images, by defect: uneven light 99.1%, occlusion 99.3%, dark 98.6%, blur 98.4%, noise 97.9%, glare 96.8% (the weakest).
- The remaining weak spot is **Speed 20 read as 30**: about 9% of Speed 20 images.
  - With only 7 real Speed 20 signs, this number has a wide margin of error.

---

## 6. Files

| File | What it does |
| --- | --- |
| `features.py` | crop, resize, equalise, redness map, HOG, LBP, digit and symbol features (`FEATURE_SETS`) |
| `augment.py` | jitter and the 6 synthetic defects |
| `model.py` | `TwoStageSignClassifier`: two scaler→PCA→SVM pipelines + threshold |
| `data.py` | loads the training set from the zip or a folder, with track ids |
| `evaluate.py` | full two-stage grouped CV + stress test |
| `sweep.py` | the wide one-factor-at-a-time search (results in `results/sweep_*.json`) |
| `experiments.py` | full-pipeline confirmations (`results/confirm*.json`) |
| `train.py` | trains the final model (P3) on everything, saves `model.joblib` |
| `predict.py` | grader entry point: `--input-dir`, `--output-csv` |
| `model.joblib` | **final model (P3)**, 9.8 MB, loaded by `predict.py` |
| `model_v1_old_pipeline.joblib` | first model (HOG + redness, no PCA), 47.8 MB, kept for reference; it cannot predict with the current code |

```bash
python sweep.py --data "Training Set.zip" --stage features1 --tag myrun
python experiments.py --data "Training Set.zip" --which confirm --seeds 3
python train.py --data "Training Set.zip"
python predict.py --input-dir test_images --output-csv predictions.csv
```

- `predict.py` only reads files ending in `.png`. It writes `file_name,class` with integer labels, and a broken image gets label 1 instead of crashing.
- Checked so far (in memory):
  - Same output on two runs, and about 2.3 ms per image.
  - Gray, transparent, 8×8, 1×1 and 2×300 inputs don't crash it.

### Open items
- Run `predict.py` grader-style on a real folder that also holds non-PNG files.
- Copy the files to the repo root for submission, since the grader runs the root `predict.py`.

---

## 7. Everything we tried (experiment log)

How to read this:
- **Errors** = wrong images out of 6,960, using track-grouped cross-validation. Lower is better.
- ✅ = kept, ❌ = worse or no gain, ➖ = a tie (kept the simpler option).
- "Screening" rows test **stage 1 only** with 1 shuffle (base = 68 errors). "Pair" rows test **only the Speed 20 vs 30 step**, on true 20/30 images (base = 47 errors).

### 7.1 First pass (in memory, before the code existed)
- HOG on the whole image, RBF SVM: weighted F1 0.957 (base).
- Linear SVM instead of RBF: 0.956 ➖
- Crop the border 8 / 10 / 12 / 15%: 0.977 / 0.977 / 0.980 / **0.984** ✅ (15%)
- Contrast at 10% crop: none 0.977, CLAHE 0.971 ❌, **global equalisation 0.979** ✅
- HSV colour histogram added: 0.972 ❌
- HOG at 64 px: 0.979 ❌
- Crop around the coloured blob (segmentation): 0.949 ❌ (the box jumps between frames)
- HOG with 6 px cells and 12 bins: 0.984 ➖. Two HOG scales: 0.983 ❌
- **HOG on the redness map added: 0.989** ✅ (Speed 30 → trucks mistakes 35 → 13)
- Speed 20 copies ×10: 0.990 ✅
- Digit-only specialist for 20 vs 30: pair errors 47 → 32 ✅
- Raw-pixel digit features: worse ❌

### 7.2 Full pipeline table (3 shuffles where stated)
- A stage 1 only: 73 errors
- B + Speed 20 copies: 66 ✅
- C + defect copies: 69, but the noisy-image score jumps 0.85 → 0.95 ✅ (robustness)
- D + stage-2 specialist: 57 ✅
- E + tuned threshold: 54 ➖ (no-threshold version later scored the same)
- F + multi-crop copies: 63 → 58 on the same folds ✅
- Test-time averaging of 3 crops: no gain ❌
- Red-ring alignment of the digits: worse (pair errors about 50 → 55) ❌
- SVM C × gamma grid: flat (0.9905–0.9910) ➖

### 7.3 Recheck round (after reviewing the brief with Codex)
- 3-class specialist for 20/30/trucks: 80 errors vs 61 ❌
- Same, with digit features: 142 ❌
- Linear SVM for stage 1 (much smaller model): 88 / 98 ❌
- **PCA to 192 numbers before the SVM: 55.5** ✅ (as good, and makes the model far smaller)
- PCA to 128: 58 ➖
- Specialist on symbol features: 54.5 ➖. On digit + symbol: 51 ➖ (later superseded)
- 64 px HOG for stage 1: 57 ➖

### 7.4 Sweep round 1: stage 1 (screening, base 68 errors)
- Crop 10 / 12 / **18** / 20%: 86 / 78 / **63** / 68 ➖ (18% is a tie)
- Size 32 / 40 / 56 / 64 px: 80 / 74 / 77 / 68 ❌
- Contrast: none 85, CLAHE 74 / 80 / 70, percentile stretch 84, gamma 80 / 90 ❌ (equalisation stays)
- Denoise median / bilateral / Gaussian: 81 / 73 / 78 ❌
- HOG 6 px cells 69, 4 px cells 79, 12 bins 70, 18 bins 72 ❌
- **Signed HOG, 18 bins: 65.** Speed 30 → trucks mistakes 14 → 5 ➖ (sent to round 2)
- Colour channels: gray only 136 (!), + blue 113, Lab a 112, Lab a+b 107, red + Lab 94, YCrCb 104, red + saturation 82 ❌ (the redness map is the right colour cue)
- **LBP texture, radius 2, 4×4 grid: 57** ✅. Radius 1: 63. 2×2 grid: 80.
- Spatial colour histogram 67–72, ink projections 65, small thumbnail 65 ➖
- PCA 96 / 384 / none: 74 / 71 / 74. Whitening 101 ❌. No scaler 73. Row L2-norm 68 ➖
- C = 3: 64 ➖. C = 30: same as C = 10. Gamma ×0.5: 65 ➖. Gamma ×2: 76 ❌
- Class weights (none, balanced, square-root, Speed 20 ×0.5 / ×2): all 68. They make no difference here.
- Other classifiers: polynomial SVM 73–75, logistic regression 135, k-NN 191, extra trees 208, gradient boosting 163 ❌
- Speed 20 copies 0 / 3 / 5 / 10: 67 / 63 / 65 / 68 ➖
- Milder jitter 69. Defect copies 0 / 2: same clean score, but 0 copies drops the damaged-image score 0.975 → 0.936 ✅ (keep 1)
- Extra mild jitter copy of every image: 68 ➖

### 7.5 Sweep round 1: Speed 20 vs 30 step (pair errors, base 47)
- **Equalise the digit band: 37** ✅
- Add symbol features 39, 8 px cells 43, zoom 80 px 44 ✅ (partly)
- Zoom 48 px 54, whole band 47, 4+8 px cells 48, 12 bins 51, no thumbnail 50, bigger thumbnail 46, tighter / looser band 48 / 52, CLAHE 49, area resize 53, crop 12 / 18% 49 / 48 ❌
- Combos: equalise + symbol 36, + 8 px cells 35, + zoom 80 37, **equalise + 8 px cells + symbol: 32** ✅ (new digit stage), equalise + zoom 80 + symbol 33, whole band + 8 px cells 34

### 7.6 Sweep round 2: stage 1 on top of LBP (screening, base = 57 errors)
- Signed HOG on red only 59, on gray only 63, on both 62 ➖ (but it was the winner in the full pipeline, see 7.7)
- LBP radius 3: 56, 3×3 grid 59, 6×6 grid 56, square-rooted LBP 53 ➖
- LBP weight ×0.75 / ×1.5: 59 / 59 ➖
- Red-HOG weight ×0.5 / ×2: 61 / 79 ❌
- Crop 18%: 58, C = 3: 56 ➖

### 7.7 Full-pipeline confirmation (3 shuffles each, mean mistakes)
- P0 old pipeline (PCA 192, old digit stage): 57.7, weighted F1 0.9917
- P1 + new digit stage: 52.3 (0.9925) ✅
- P2 + LBP: 48.3 (0.9930) ✅
- **P3 + signed HOG: 42.7 (0.9939)** ✅ **final**. Better than P0 and P2 on every shuffle, and better on damaged images too.
- P4 P3 + square-root LBP: 42.7 ➖
- P5 signed HOG on red only: 44.0 ➖
- P6 P3 without threshold tuning: 44.0 ➖
- P7 P3 with C = 3: 43.0 ➖

### 7.8 Ensemble check
- Several screening variants make *different* mistakes. The best 3-model vote found reached 46 vs 53 for the best single model.
- ❌ Not used. That trio was the best of ~3,600 combinations, so its gain is mostly luck of the search. It would also triple the model size and run time and make the code harder to change in the 2-hour task. Codex agreed.

### 7.9 Engineering notes found along the way
- OpenCV CLAHE objects are not safe to share between threads, so they're now created per image.
- Python crashed when several models trained at once on small feature sets (under 1,000 numbers). The likely cause is scikit-learn's automatic PCA solver choice, so it's now fixed to the "randomized" solver. No crashes since.
- Class weights and C ≥ 10 gave exactly the same error counts. The likely reason is that the training data is almost perfectly separable at that point. That's not proven.
