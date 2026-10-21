# Traffic Sign Recognition: Abdallah's Pipeline

**Result:** weighted F1 **0.992** on honest, track-grouped cross-validation (about 55 mistakes out of 6,960 images).
That uses only classical image processing (crop, histogram equalisation, a colour map, HOG) and classical ML (SVMs).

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
- **Each track is one real sign filmed 30 times** while the car drives past. Frames of one track are near-duplicates.
- Sizes range from 25 to 216 px. The sign fills the image except for a margin of about 10%.
- **The hard part is Speed 20 vs Speed 30.** Only the left digit differs, and Speed 20 has just 7 real signs to learn from.
- The score is **weighted F1**: each class's F1, weighted by how many test images it has.

$$F1_c = \frac{2\,P_c R_c}{P_c + R_c}, \qquad \text{weighted }F1 = \sum_c \frac{n_c}{N}\,F1_c$$

---

## 2. How we measure: split by track, never by image

![grouped cv](img/grouped_cv.svg)

- With a random image split, frame 7 can sit in validation while its twins (frames 6 and 8) sit in training. The model then looks better than it is.
- So every number in this document uses **`StratifiedGroupKFold`**: 5 folds, grouped by track and stratified by class, repeated with up to 3 shuffles.
- Augmented copies are made **only from training-fold images**, so no validation image is ever seen in training.
- **Stress test:** every validation image is also scored after each fake defect (glare, occlusion, blur, noise, darkness, uneven light). The hidden test set is said to contain such defects.

---

## 3. The pipeline, stage by stage

![regions](img/regions.svg)

### 3.1 Preprocessing: crop, then resize

- **Chosen:** remove a fixed **15% from each edge**, then resize to **48×48** with area interpolation.
- Why: GTSRB keeps background around the sign. Cutting it removes noise like trees and sky, and the sign then fills the frame.

| Option tried | Weighted F1 | Verdict |
| --- | ---: | --- |
| No crop | 0.957 | background confuses HOG |
| Crop 8% / 10% / 12% | 0.977 / 0.977 / 0.980 | better |
| **Crop 15%** | **0.984** | best |
| Colour-segmentation crop (largest coloured blob) | 0.949 | ❌ worse: the box jumps around between frames, so HOG cells no longer line up |

- **Contrast:** the HOG input is the gray image after **global histogram equalisation**.

| Contrast option (10% crop) | Weighted F1 |
| --- | ---: |
| None | 0.977 |
| CLAHE (local equalisation) | 0.971 |
| **Global equalisation** | **0.979** |

- CLAHE boosts local texture noise inside the small sign. Global equalisation simply stretches dark or washed-out images to full range.

### 3.2 Stage-1 features: shape plus colour

- **HOG on the equalised gray image:** 48×48 window, 8 px cells, 16 px blocks, 9 orientation bins, giving **900 numbers**.
  - It describes edge directions per cell: the ring, the digits, the arrow, the diamond.
- **HOG on a "redness" map:** another **900 numbers**.

$$\text{red}(x,y) = \operatorname{clip}\!\left(3\cdot\frac{R - \max(G,B)}{R+G+B+1},\;0,\;1\right)$$

- Dividing by the brightness $R+G+B$ makes the map **ignore lighting**: a red ring is red in the shade and in the sun.
- It separates red-ring signs (20, 30, trucks) from the blue "go straight" and the yellow-white "priority" signs. It also outlines the red truck symbol.

| Feature option (15% crop) | Weighted F1 | Mistakes |
| --- | ---: | ---: |
| HOG gray (8 px cells, 9 bins) | 0.984 | 113 |
| HOG gray (6 px cells, 12 bins) | 0.984 | 109 |
| HOG gray at 48 px + 24 px (two scales) | 0.983 | 119 |
| HSV colour histogram added (10% crop, CLAHE run) | 0.972 vs 0.971 without | n/a |
| **HOG gray + HOG redness** | **0.989** | **73** |

- Adding the redness map cut **"Speed 30 mistaken for No trucks" from 35 to 13 cases**.

### 3.3 Stage-1 classifier: RBF SVM

- `StandardScaler`, then `SVC(kernel="rbf", C=10, gamma="scale", class_weight="balanced")`.
- `class_weight="balanced"` makes a mistake on rare Speed 20 cost about 10× more, so the model doesn't ignore it.

| Classifier (same features) | Weighted F1 |
| --- | ---: |
| Linear SVM (baseline HOG, no crop) | 0.9564 |
| **RBF SVM** (baseline HOG, no crop) | **0.9565** (tie; RBF kept, it also handles the stage-2 digit features) |
| RBF SVM, $C \in \{3,10,30\}$, $\gamma \in \{0.5,1,2\}\times$ default | 0.9905 – 0.9910 (flat) |

- The grid is flat, so the default $\gamma = 1/(\text{features}\cdot\text{variance})$ and $C=10$ are kept. The gains came from **features, not tuning**.

### 3.4 Stage 2: a Speed 20 vs Speed 30 specialist

- When stage 1 says "0 or 1", a **second SVM** looks only at the digits:
  - Zoom the cropped sign to 64×64.
  - Take the **digit band** (rows 20–80%, columns 8–92%) and stretch its contrast to 0–1.
  - Compute fine **HOG (4 px cells) on the left half only**, the "2" or "3", giving 2,268 numbers. Add a **24×14 thumbnail** of the band, giving 336 numbers.
- Its decision is $s(x)$, the SVM score. The model predicts **Speed 20 if $s(x) < t$**.
  - The threshold $t$ is picked by an inner grouped CV on training data only. It came out at $t = -0.1$, close to the default 0.

| Option for 20 vs 30 | 20/30 pair mistakes |
| --- | ---: |
| Stage 1 alone | ~50 |
| **Specialist, fixed digit band** | **~30** |
| Specialist with the band aligned to the detected red ring (ellipse fit) | ~55 ❌ ring fit is unstable on small or blurry signs |
| Raw pixel thumbnail only | ~87 ❌ |

### 3.5 Training data tricks

- **Speed 20 jitter ×10:** each Speed 20 image gets 10 copies with rotation ±8°, scale 0.92–1.08, shift up to 4% and gamma 0.6–1.6, and some get a light blur. This gives the rare class more poses.
- **One defect copy of every image:** glare, occlusion (10–25% of the sign), blur (focus or motion), noise, darkness or a lighting ramp.
- **Multi-crop copies:** each image is added again with a 12% and an 18% crop, so the model tolerates signs that aren't perfectly centred.

| Training data | Clean F1 | Noise | Glare | Blur | Dark |
| --- | ---: | ---: | ---: | ---: | ---: |
| Originals only | 0.989 | 0.851 | 0.943 | 0.953 | 0.964 |
| + Speed 20 jitter | 0.990 | 0.845 | 0.942 | 0.947 | 0.965 |
| **+ defect copies** | **0.990** | **0.952** | **0.959** | **0.968** | **0.980** |
| + stage 2 + threshold | 0.992 | 0.959 | 0.960 | 0.970 | 0.982 |

- Defect copies don't change the clean score, but they **make the model far tougher on damaged images**: noise went from 0.85 to 0.95.
- Multi-crop training gave 58 vs 63 mistakes on the same folds.
- Test-time averaging over three crops added nothing (54–59 vs 57–58 mistakes), so `predict.py` stays single-pass.

![ablation](img/ablation.svg)

---

## 4. Ideas considered and rejected (or parked)

- **Segmentation-based cropping** (colour masks, contours, ring fitting): tested twice and **worse** both times, because a fixed crop is more stable on GTSRB.
- **Bigger HOG / more scales / colour histograms:** no gain over the simpler features.
- **CLAHE:** slightly worse than global equalisation.
- **Hyper-parameter search:** flat, so the defaults were kept.
- **Test-time crop averaging:** no gain and 3× slower.
- **Grouping test images into tracks and voting:** probably accurate, but it depends on which other images are in the test batch. It's risky and arguably outside the rules, so it's not used.
- **Deep learning / CNNs:** forbidden by the brief.

---

## 5. Final scores (grouped CV, 3 shuffles)

Confusion matrix, summed over 3 shuffles (rows = true, columns = predicted):

| true \ pred | 0 | 1 | 2 | 3 | 4 |
| --- | ---: | ---: | ---: | ---: | ---: |
| **0** Speed 20 | 189 | 20 | 0 | 1 | 0 |
| **1** Speed 30 | 10 | 2194 | 15 | 0 | 1 |
| **2** No trucks | 0 | 3 | 2006 | 0 | 1 |
| **3** Priority | 0 | 1 | 0 | 1319 | 0 |
| **4** Straight | 0 | 0 | 2 | 0 | 1198 |

*(One shuffle shown, for config E: two-stage with tuned threshold, before multi-crop.)*

- Remaining weak spots: **Speed 20 read as 30** (about 10% of Speed 20) and **dark Speed 30 read as No trucks**.
- Caveat: there are only 7 Speed 20 signs, so the Speed 20 numbers have a wide margin of error.

---

## 6. Files

| File | What it does |
| --- | --- |
| `features.py` | crop, resize, equalise, redness map, HOG (stage-1 and stage-2 features) |
| `augment.py` | jitter and the 6 synthetic defects |
| `model.py` | `TwoStageSignClassifier` (two SVMs + threshold) |
| `data.py` | loads the training set from the zip or a folder, with track ids |
| `evaluate.py` | grouped CV + stress test, the A–E table |
| `experiments.py` | the SVM C/γ grid |
| `train.py` | trains on everything, saves `model.joblib` |
| `predict.py` | grader entry point: `--input-dir`, `--output-csv` |

```bash
python evaluate.py --data "Training Set.zip"
python train.py --data "Training Set.zip"
python predict.py --input-dir test_images --output-csv predictions.csv
```

- `predict.py` only reads files ending in `.png`. It writes `file_name,class` with integer labels, and a broken image gets label 1 instead of crashing.
- Checked so far: same output on two runs, about 9 ms per image, and gray, transparent, 8×8 and 1×1 inputs all handled.

### Open items

- `model.joblib` is **47.8 MB** (about 6,800 support vectors). That's too big for the agreed space budget, and it needs shrinking, for example with fewer training copies or PCA.
- A full grader-style run (fresh folder, extra non-PNG files) is still to do.
- Move the files to the repo root for submission, as the grader runs the root `predict.py`.
