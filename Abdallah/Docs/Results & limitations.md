# Results & limitations

**Split:** 5,550 training images and 1,410 test images. Random, stratified by class, seed 42. Pictures of the same physical sign stay together.

Each of the five folds uses **4,440 training images + 1,110 validation images**. The test images stay separate.

**Average across folds:** accuracy **99.32%**, weighted F1 **0.99295**.

Accuracy means the percentage of correct answers. Weighted F1 balances correct detections and false predictions, giving larger classes more weight. Higher is better.

## Results and mistake images

Image labels show **actual sign > model prediction**. Every mistake is pictured, with its original filename.

| Fold / set | Accuracy | Weighted F1 | Mistakes | What went wrong | Images |
|---|---:|---:|---:|---|---|
| Fold 1 | 99.82% | 0.99817 | 2 | Two 20 signs became 30. Black patches cover parts of the digits. | ![[holdout_fold_1.png\|440]] |
| Fold 2 | 99.73% | 0.99732 | 3 | Two 30 signs became 20; one truck sign became 30. The pictures are dark, blurry or washed out. | ![[holdout_fold_2.png\|440]] |
| Fold 3 | 99.28% | 0.99273 | 8 | Four 20/30 swaps; three 30 signs became trucks; one truck became straight. Several pictures have strong glare or darkness. | ![[holdout_fold_3.png\|440]] |
| Fold 4 | 99.37% | 0.99350 | 7 | Five errors involve one 20 sign. Two other signs became trucks. Blur, dark patches and glare are visible. | ![[holdout_fold_4.png\|440]] |
| Fold 5 | 98.38% | 0.98303 | 18 | Fifteen 20 signs became 30; three became the reverse. This fold trains on only four physical 20 signs. It correctly reads 75% of the held-out 20 images. | ![[holdout_fold_5.png\|440]] |
| Test | 99.86% | 0.99858 | 2 | One dark, partly covered 20 became 30. One glare-covered 30 became trucks. | ![[holdout_test.png\|440]] |

## Main limits

- **20 versus 30 is the main problem:** 30 of the 38 validation mistakes. Overall, only **86.11%** of validation Speed 20 images were recognized.
- All mistake images are small: their shorter side is **26-43 pixels**. Some digits are covered; others still look readable.
- The test contains only **one physical Speed 20 sign**, so its strong score does not mean this class is solved.
- These test images were excluded in this run, but were used in earlier experiments.
- The visible defects may explain mistakes, but we have not proved each cause.

**Where are the originals?** In the repository's Training_Set folder, under the actual class number and the filename shown in each image.



## Brief terms

- **HOG:** counts edge directions to describe shapes and digits.
- **LBP:** compares neighbouring pixels to describe local texture.
- **PCA:** reduces feature numbers; here each stage keeps 192 components.
- **SVM:** learns boundaries between sign classes from those features.
- **Augmentation:** creates modified training copies, not new independent signs.
- **Track / grouped CV:** one real sign’s frames stay together during validation.
- **OOF:** a prediction from a model that did not train on that sign.
- **Weighted / macro F1:** combine precision and recall; weight classes by image count / equally.

## Pipeline critique (brief)

Measured findings and possible risks from both Claude reviews and our checks. Proposed fixes still need testing.

| # | Finding | Suggested action | Examples |
|---|---|---|---|
| 1 | 15% cropping can cut off corner signs. | Compare smaller crops; retrain all stages for each setting. | ![[critique-crop.png\|360]]<br>![[critique-b-crop.png\|360]] |
| 2 | Fixed digit windows miss shifted digits. | Test position augmentation; retry alignment only against its previously failed baselines. | ![[critique-windows.png\|360]]<br>![[critique-b-windows.png\|360]] |
| 3 | HOG depends on edge positions within its grid. | Train every class with shifts, rotation and scale variation. | ![[critique-hog.png\|360]]<br>![[critique-b-hog.png\|360]] |
| 4 | Noise and blur change LBP patterns; LBP nevertheless improved validation. | Compare with/without LBP on damaged images before changing it. | ![[critique-lbp.png\|360]]<br>![[critique-b-lbp.png\|360]] |
| 5 | Colour loss weakens redness; its role in JPEG errors remains unproven. | Keep gray features; inspect per-defect, per-class errors. | ![[critique-redness.png\|360]]<br>![[critique-b-redness.png\|360]] |
| 6 | Pixel thumbnails change strongly with alignment. | Compare removing thumbnails and improving alignment. | ![[critique-thumbnails.png\|360]]<br>![[critique-b-thumbnails.png\|360]] |
| 7 | PCA 192 was supported by experiments; no fault was demonstrated. | Keep it unless a repeatable comparison improves rare-class performance. | ![[critique-pca.png\|360]]<br>![[critique-b-pca.png\|360]] |
| 8 | Only seven independent Speed 20 signs; challenge recall was 51.4%. | Report per-sign uncertainty; augmented copies are not new signs. | ![[critique-rare.png\|360]]<br>![[critique-b-rare.png\|360]] |
| 9 | Only Speed 20 gets geometric jitter; synthetic border cues are a possible bias. | Compare balanced geometric augmentation across classes using a matched copy budget. | ![[critique-rare.png\|360]]<br>![[critique-b-rare.png\|360]] |
| 10 | 12%/18% crops stay centred; crop averaging showed no gain. | Add translation coverage; do not assume more centred views solve shifting. | ![[critique-crop.png\|360]]<br>![[critique-b-crop.png\|360]] |
| 11 | Shift/scale accuracy is 63.3%; translation, scale, border filling and clipping were mixed. | Test each factor separately before blaming the crop alone. | ![[critique-robustness.png\|360]]<br>![[critique-b-robustness.png\|360]] |
| 12 | Heavy JPEG accuracy is 75.3%; false straight-sign predictions also increase under challenge. | Inspect JPEG-specific confusion; test compression augmentation with a different encoder. | ![[critique-robustness.png\|360]]<br>![[critique-b-robustness.png\|360]] |
| 13 | 34/38 errors are early frames; size, blur and defects are confounded. Some digits remain readable. | Break down errors by size/defect; use a blind readability check before declaring information lost. | ![[critique-thumbnails.png\|360]]<br>![[critique-b-thumbnails.png\|360]] |
| 14 | Hard routing leaves 612/726 challenge errors outside the combiner’s repairable 20/30 swaps. | Measure routing first; test cautious top-two routing and non-speed false alarms. | ![[critique-routing.png\|360]]<br>![[critique-b-routing.png\|360]] |
| 15 | Combiner margins may shift between smaller inner-fold models and the final refit. | Check score calibration on grouped held-out signs; margins are not probabilities. | ![[critique-pca.png\|360]]<br>![[critique-b-pca.png\|360]] |
| 16 | Class mix affects precision and weighted F1; pure prior shift alone preserves fixed per-class recall. | Report macro F1 and each class’s recall; test prior sensitivity without claiming recall must fall. | ![[critique-metrics.png\|360]]<br>![[critique-b-metrics.png\|360]] |
| 17 | About 205 variants reused 232 signs; new shuffles test stability, not independent generalization. | Freeze selection rules and use genuinely blind signs when permitted. | ![[critique-validation.png\|360]]<br>![[critique-b-validation.png\|360]] |
| 18 | Stress shares training generators; challenge reuses signs, has an artificial defect mix and influenced selection. | Reserve fresh conditions once; synthetic F1 cannot predict the hidden score. | ![[critique-validation.png\|360]]<br>![[critique-b-validation.png\|360]] |
| 19 | No direct leakage was found; perfect training fit alone does not prove harmful overfitting. | Keep track exclusions and nested scaler/PCA/SVM/combiner fitting intact. | ![[critique-validation.png\|360]]<br>![[critique-b-validation.png\|360]] |
| 20 | The strong holdout test covers 47 signs, only one Speed 20 sign; these images appeared in earlier research. | Treat it as held out from this fit, not historically unseen data. | ![[critique-artifact.png\|360]]<br>![[critique-b-artifact.png\|360]] |
| 21 | Whole street scenes need localization, but their presence in hidden inputs is unconfirmed. | Confirm the input contract before adding a sign detector. | ![[critique-scene.png\|360]]<br>![[critique-b-scene.png\|360]] |
| 22 | Root predict.py runs another pipeline. Model files exist, so a zero score was not established. | Connect the intended model and count fallback-to-30 errors instead of hiding failures. | ![[critique-entrypoint.png\|360]]<br>![[critique-b-entrypoint.png\|360]] |
| 23 | Root NumPy/OpenCV pins differ from the trained versions; compatibility is unverified. | Use tested pins and smoke-test the exact grading command in a clean environment. | ![[critique-entrypoint.png\|360]]<br>![[critique-b-entrypoint.png\|360]] |
| 24 | The current 80% model is valid for evaluation; it contains six of seven Speed 20 signs. | Keep it separate from the deliberately chosen final submission refit. | ![[critique-artifact.png\|360]]<br>![[critique-b-artifact.png\|360]] |
| 25 | Small gains may reflect random variation or trade one condition/class against another. | Use the same grouped folds, matched budgets and track-level uncertainty; check a frozen reserve once. | ![[critique-metrics.png\|360]]<br>![[critique-b-metrics.png\|360]] |

Figures refer to the earlier [grouped evaluation](../research/results/training_cv_20261029.json), not the reserved test above. Images illustrate mechanisms; they do not prove the suggested fixes.
