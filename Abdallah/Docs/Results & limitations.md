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


## How the pipeline addresses defectsThese examples show the image problems and how they are addressed:

Each row has three labelled panels: real images, processing outputs or illustrative training copies. The pipeline learns robustness; it does not detect and repair each defect separately. Digit-region illustrations are approximate; the specialist also uses centre features.

| Problem                          | Example images | Response and limitation                                                                                      |
| -------------------------------- | -------------- | ------------------------------------------------------------------------------------------------------------ |
| **Background and framing**       | ![[abdallah-problem-background-1.png\|140]] ![[abdallah-problem-background-2.png\|140]] ![[abdallah-problem-background-3.png\|140]] | Remove background with a fixed crop; vary crops during training. Strongly off-centre signs remain difficult. |
| **Darkness and weak contrast**   | ![[abdallah-problem-darkness-1.png\|140]] ![[abdallah-problem-darkness-2.png\|140]] ![[abdallah-problem-darkness-3.png\|140]] | Equalization increases contrast; redness preserves colour cues. Neither restores destroyed detail.           |
| **Glare and occlusion**          | ![[abdallah-problem-occlusion-1.png\|140]] ![[abdallah-problem-occlusion-2.png\|140]] ![[abdallah-problem-occlusion-3.png\|140]] | Train with similar defects. A completely covered digit may remain unreadable.                                |
| **Blur, noise and tiny signs**   | ![[abdallah-problem-blur-1.png\|140]] ![[abdallah-problem-blur-2.png\|140]] ![[abdallah-problem-blur-3.png\|140]] | Use regional features and damaged training copies. Resizing cannot restore missing information.              |
| **Too few Speed 20 examples**    | ![[abdallah-problem-imbalance-1.png\|140]] ![[abdallah-problem-imbalance-2.png\|140]] ![[abdallah-problem-imbalance-3.png\|140]] | Add ten jittered copies per image. These provide variation, but no new physical signs.                       |
| **Similarity between 20 and 30** | ![[abdallah-problem-similarity-1.png\|140]] ![[abdallah-problem-similarity-2.png\|140]] ![[abdallah-problem-similarity-3.png\|140]] | Focus the specialist on the left digit and combine both stages’ scores.                                      |

These examples illustrate the techniques compared. **Their wins and losses come from validation results, not from judging these individual pictures.**

|Area|Representative example|Overall result|
|---|---|---|
|**Sign localization**| ![[abdallah-tech-localization-1.png\|140]] ![[abdallah-tech-localization-2.png\|140]] ![[abdallah-tech-localization-3.png\|140]] |Fixed cropping won overall. Automatic boundaries varied between images.|
|**Contrast**| ![[abdallah-tech-contrast-1.png\|140]] ![[abdallah-tech-contrast-2.png\|140]] ![[abdallah-tech-contrast-3.png\|140]] |Global histogram equalization won.|
|**Image cleanup**| ![[abdallah-tech-cleanup-1.png\|140]] ![[abdallah-tech-cleanup-2.png\|140]] ![[abdallah-tech-cleanup-3.png\|140]] |Filters remove noise but can also weaken useful strokes. No final improvement was demonstrated.|
|**Colour features**| ![[abdallah-tech-colour-1.png\|140]] ![[abdallah-tech-colour-2.png\|140]] ![[abdallah-tech-colour-3.png\|140]] |Redness-map HOG added useful information beyond grayscale. Bright areas in the map indicate stronger redness.|
|**Shape and texture**| ![[abdallah-tech-shape-1.png\|140]] ![[abdallah-tech-shape-2.png\|140]] ![[abdallah-tech-shape-3.png\|140]] |HOG describes edge directions; LBP describes local texture. Both were retained. LBP colours represent pattern codes.|
|**Keypoint descriptors**| ![[abdallah-tech-keypoints-1.png\|140]] ![[abdallah-tech-keypoints-2.png\|140]] ![[abdallah-tech-keypoints-3.png\|140]] |Dense SIFT samples local patches. It and bag-of-words alternatives lost to the final feature combination.|
|**Classifiers**| ![[abdallah-tech-classifier-1.png\|140]] ![[abdallah-tech-classifier-2.png\|140]] ![[abdallah-tech-classifier-3.png\|140]] |RBF SVM remained the chosen classifier. The displayed Speed 20 prediction was checked using the saved model.|
|**Feature reduction**| ![[abdallah-tech-pca-1.png\|140]] ![[abdallah-tech-pca-2.png\|140]] ![[abdallah-tech-pca-3.png\|140]] |PCA reduces **numbers**, rather than image dimensions. PCA 192 preserved performance and reduced model size.|
|**20/30 specialist**| ![[abdallah-tech-specialist-1.png\|140]] ![[abdallah-tech-specialist-2.png\|140]] ![[abdallah-tech-specialist-3.png\|140]] |The specialist examines the distinguishing digit plus surrounding centre information. Retained.|
|**Synthetic digit transplant**| ![[abdallah-tech-transplant-1.png\|140]] ![[abdallah-tech-transplant-2.png\|140]] ![[abdallah-tech-transplant-3.png\|140]] |A real “2” was pasted into a different sign. It did not improve the full pipeline and was rejected.|
|**Ensembles and crop averaging**| ![[abdallah-tech-ensemble-1.png\|140]] ![[abdallah-tech-ensemble-2.png\|140]] ![[abdallah-tech-ensemble-3.png\|140]] |Averaging predictions across these views gave no reliable gain. **Multiple crops remain useful during training.**|
|**Latest improvements**| ![[abdallah-tech-latest-1.png\|140]] ![[abdallah-tech-latest-2.png\|140]] ![[abdallah-tech-latest-3.png\|140]] |More realistic defect copies and combining both stages’ scores were adopted.|


## Abdallah folder: quick guide

| Folder | Contains |
|---|---|
| `pipeline/` | Final preprocessing, features, classifier and training helpers. |
| `research/` | Experimental alternatives and evaluation scripts; unused during prediction. |
| `research/results/` | JSON experiment scores and CSV per-image predictions. |
| `Docs/` | Full explanation (`agents.md`), this results note, PDF export and pipeline diagrams. |
| `Docs/img/` | Figures and error galleries; `critique/` holds critique examples, `examples/` holds the panels above. |
| `.venv-training/` | Local Python environment; not pipeline code. |

**Main files:**
- `train.py`: splits by physical sign, runs grouped CV, evaluates the reserved test and saves the training-partition model.
- `predict.py`: loads `model.joblib`, classifies PNGs and writes a prediction CSV.
- `model.joblib`: saved scalers, PCA, SVMs and score combiner; `model_before_*.joblib` / `model_v1_old_pipeline.joblib` are backups.
- `requirements.txt`: Python dependencies. `dummy.txt`: placeholder.

**Inside `pipeline/`:**
- `config.py`: class labels and pipeline settings.
- `images.py`: image decoding, fixed crop, resizing and redness map.
- `features.py`: whole-sign HOG/LBP and specialist digit/centre features.
- `classifier.py`: both SVM stages and their score combination.
- `augment.py`: jitter and synthetic defects.
- `data.py`: loads labels and physical-sign groups.
- `training.py`: builds augmented copies and extracts features in parallel.
- `__init__.py`: package overview.

**Inside `research/`:**
- `evaluate.py`: grouped CV and synthetic stress evaluation.
- `experiments.py` / `sweep.py`: named comparisons / broad variant screening.
- `methods.py` / `variants.py`: alternative processing methods / feature definitions.
- `cascade.py`: configurable experimental two-stage classifier.
- `challenge.py`: additional defect generators for challenge evaluation.
- `error_gallery.py`: creates images of misclassified examples.
- `__init__.py`: experiment overview and usage.
