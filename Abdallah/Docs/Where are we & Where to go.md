# Where are we & Where to go?

**In one line:** the pipeline reads **99.32%** of unseen signs correctly on average, its weak spot is **Speed 20 against Speed 30**, and the next step is a fairer test plan before changing anything.

| | Today |
|---|---|
| Average across the five folds | accuracy **99.32%**, weighted F1 **0.99295** |
| Locked test (1,410 images) | accuracy **99.86%**, 2 mistakes |
| Weakest class | Speed 20: only **86.11%** of its validation images recognised |
| Main mistake | 20 against 30: **30 of the 38** validation mistakes |
| Known blind spots | off-centre signs **63.3%**, heavily compressed images **75.3%** |

Accuracy means the percentage of correct answers. Weighted F1 balances correct detections and false predictions, giving larger classes more weight. Higher is better.

# Part 1 - Where we are

## 1. The data and how it is split

**Split:** 5,550 training images and 1,410 test images. Random, balanced by class, seed 42. Pictures of the same real sign stay together.

**How the split is made**

- **232 real signs.** Each was photographed 30 times as a car drove past: 232 x 30 = **6,960 images**.
- 47 signs are drawn at random, balanced per class, and **locked as the test**.
- The other 185 are dealt into **5 groups of 37 signs**, again balanced per class.
- Each sign is in exactly one group. Each fold checks one group and trains on the other four (148 signs).
- The same seed gives the same test set and the same folds on every run, as long as the image files do not change. The exact sign numbers are saved in the results file.

Each of the five folds uses **4,440 training images + 1,110 validation images**. The test images stay separate.

<img class="big" src="img/explain/01-the-data.png" width="860">

**Why by real sign, not by photo**

- The 30 photos of one sign show the same sign and the same background, a moment apart. Each photo has its own drawn damage, but the sign underneath is the same.
- Split by photo, and photo 7 lands in the test while photos 6 and 8 are in training. The test then asks "have you seen this sign before?", not "can you read a sign you never saw?".
- The TA's signs will be ones we never saw. So only the by-sign score predicts our grade.

<img class="big" src="img/examples/abdallah-same-sign-photos.png" width="820">

| Row | What you see | What it tells us |
|---|---|---|
| A | Six different real signs | Different signs really look different. |
| B | One real sign, first photo to last | Same sign, same wall behind it. It only gets bigger as the car comes closer. |
| C | That same sign, six photos in a row | The sign is the same every time. Only the drawn damage changes. |

If the model trained on photo 17, it already knows this sign when it meets photo 18. So all 30 photos of a sign stay together.

**The folds use the same idea as the test set**

- Test set: signs the model never saw, used once at the end.
- Each fold: the checked group holds signs that fold's model never saw.
- Both answer the same question, "can it read a sign it has not seen?". The folds ask it five times on training data; the test asks it once on locked data.

<img class="big" src="img/explain/02-locking-the-test.png" width="860">

<img class="big" src="img/explain/03-building-the-folds.png" width="860">

<img class="big" src="img/explain/04-exact-fold-membership-1.png" width="860">

<img class="big" src="img/explain/05-exact-fold-membership-2.png" width="860">

## 2. What the model trains on: originals plus copies

**The model does not train on those 4,440 images alone.** Each image is used 4 times: the original, one damaged copy, and two copies with a looser and a tighter crop. Each Speed 20 image also gets 10 slightly rotated or shifted copies. For the saved model that is 5,550 x 4 + 180 x 10 = **24,000 training pictures**. Copies are new looks at the same signs, not new signs. Validation and test images are never copied.

Nothing is static: every copy gets fresh random settings.

| Copy type | Who gets it | How many | What changes | What is random each time |
|---|---|---|---|---|
| Crop copies | every image | 2 | border cut a little looser (12%) and tighter (18%) than the usual 15% | nothing: fixed 12% and 18% |
| Jitter copies | Speed 20 only | 10 | small rotation, shift, zoom, brightness; sometimes light blur | rotation up to 8 degrees, zoom 0.92-1.08, shift up to 4%, brightness |
| Damaged copy, simple kind | every image, half the time | 1 in total | soft glare, strip from an edge, blur, noise, darkness or uneven light | glare: position, size, strength. Strip: which side, thickness (10-25%), colour. Blur: focus or motion, strength, direction. Noise and darkness: strength. Uneven light: direction and range |
| Damaged copy, realistic kind | the same single copy, the other half | | dark patch on the centre, thin dark bars, hard white glare, "far away", or far away plus glare / noise / uneven light | patch: shape, size, position, darkness. Bars: one or two, angle, position, thickness. Hard glare: position, size. Far away: shrunk to 14-24 pixels |

<img class="big" src="img/examples/abdallah-training-copies.png" width="720">

<img class="big" src="img/explain/06-inside-one-fold.png" width="860">

## 3. The current pipeline

<img class="big" src="img/abdallah-pipeline-sketch.png" width="960">

**In short:** the image is cropped, described twice as numbers, and judged. Judge 1 picks one of the 5 signs. If it says 20 or 30, a referee weighs Judge 1 against Judge 2, the 20-versus-30 specialist.

### 3.1 Look 1: what Judge 1 receives (4,544 numbers)

<img class="big" src="img/explain/07-whole-sign-features.png" width="860">

| Step | What happens | Why we do it |
|---|---|---|
| 1. Cut 15% off each edge | The border around the sign is removed | The photos carry about 10% background. Tested 8 / 10 / 12 / 15%: 15% scored best. |
| 2. Resize to 48 x 48 | Every sign becomes the same size | So the numbers mean the same thing for a tiny and a large photo. Other sizes made more mistakes (74-80 against 68). |
| 3. Grey copy, contrast stretched | Dark and washed-out photos are spread over the full range | Fixes poor lighting cheaply. It beat no stretching (85 mistakes) and the fancier methods (70-80). |
| 4. Edge directions (HOG) on the grey copy: 1,800 | Counts which way the edges point, in small squares | Edges describe the ring and the digits, and barely change with brightness. |
| 5. "How red" map, then the same edge counts: 1,800 | A picture where white means red | Keeps the red ring that grey throws away. Speed 30 mistaken for trucks fell from 35 to 13. Grey alone: 136 mistakes against 68. |
| 6. 18 directions over the full circle | A dark-to-light edge counts differently from light-to-dark | Tells a dark symbol on white from the reverse. Speed 30 mistaken for trucks fell again, 14 to 5. |
| 7. Texture (LBP): 944 | Each pixel is compared with 8 neighbours, patterns counted in a 4 x 4 grid | Adds fine detail the edge counts miss. Mistakes fell from 68 to 57. |
| 8. Rescale every number | All numbers brought to the same scale | So no measurement wins just because its numbers are bigger. |
| 9. Squeeze to 192 numbers (PCA) | Keeps the 192 strongest combinations | Just as accurate, and the saved model becomes far smaller. |

### 3.2 Look 2: what the specialist receives (4,260 numbers)

<img class="big" src="img/explain/08-digit-features.png" width="860">

| Step | What happens | Why we do it |
|---|---|---|
| 1. Cut 15%, resize to 64 x 64, grey | A bigger copy than Look 1 | The digits need more pixels to be told apart. |
| 2. Digit band, contrast stretched | The wide strip that holds the digits (rows 20-80%, columns 8-92%) | Looks only where the digits are. Stretching the band cut 20/30 mistakes from 47 to 37. |
| 3. Left digit, edge directions: 432 | The left part of the band, the "2" or the "3" | Speed 20 and Speed 30 differ **only** in the left digit. |
| 4. Small picture of the band: 336 | A 24 x 14 thumbnail | Gives the rough look of both digits. Removing it made things worse (50 against 47). |
| 5. Sign centre, fine edge directions: 2,916, and small picture: 576 | The middle square of the sign, in finer detail | Catches the centre symbol as a whole. With steps 2-5 together, 20/30 mistakes reached 32. |
| 6. Rescale, squeeze to 192 | Same as Look 1 | Same reasons. |
| 7. Trained on Speed 20 and 30 only | The specialist never sees the other three signs | It spends all its effort on the one hard question. |

### 3.3 The decision: two judges and a referee

<img class="big" src="img/explain/09-the-decision.png" width="860">

| Step | What happens | Why we do it |
|---|---|---|
| 1. Judge 1 picks one of the 5 signs | An RBF SVM on Look 1 | It made the fewest mistakes of all models tried (68; next best 73-75). |
| 2. Trucks, priority or straight: final | Judge 1's answer is kept | Judge 1 is rarely wrong there: only about 13 of its mistakes are outside 20/30. |
| 3. 20 or 30: ask the specialist | Judge 2 scores the image, "more 20 or more 30" | Most mistakes are 20 against 30. The specialist cut them from 47 to 32. |
| 4. The referee decides | A small logistic model weighs Judge 1's own 20-versus-30 score against Judge 2's | Two opinions beat one: mistakes fell from 43 to 37 compared with the specialist deciding alone. |
| 5. The referee learns from unseen-sign scores | Its training scores come from judges that never saw that sign | Otherwise it would learn to trust over-confident scores. |
| 6. Unreadable file: Speed 30 | A fixed answer | One bad file must not stop the run; Speed 30 is the most common class. |

**Known weakness:** a speed sign that Judge 1 calls "trucks" never reaches the specialist, so nothing can rescue it.

## 4. Results, fold by fold

Image labels show **actual sign > model prediction**. Every mistake is pictured, with its original filename.

| Fold / set | Accuracy | Weighted F1 | Mistakes | What went wrong | Images |
|---|---:|---:|---:|---|---|
| Fold 1 | 99.82% | 0.99817 | 2 | Two 20 signs became 30. Black patches cover parts of the digits. | <img src="img/holdout_fold_1.png" width="330"> |
| Fold 2 | 99.73% | 0.99732 | 3 | Two 30 signs became 20; one truck sign became 30. The pictures are dark, blurry or washed out. | <img src="img/holdout_fold_2.png" width="330"> |
| Fold 3 | 99.28% | 0.99273 | 8 | Four 20/30 swaps; three 30 signs became trucks; one truck became straight. Several pictures have strong glare or darkness. | <img src="img/holdout_fold_3.png" width="330"> |
| Fold 4 | 99.37% | 0.99350 | 7 | Five errors involve one 20 sign. Two other signs became trucks. Blur, dark patches and glare are visible. | <img src="img/holdout_fold_4.png" width="330"> |
| Fold 5 | 98.38% | 0.98303 | 18 | Fifteen 20 signs became 30; three became the reverse. This fold trains on only four physical 20 signs. It correctly reads 75% of the held-out 20 images. | <img src="img/holdout_fold_5.png" width="330"> |
| Test | 99.86% | 0.99858 | 2 | One dark, partly covered 20 became 30. One glare-covered 30 became trucks. | <img src="img/holdout_test.png" width="330"> |

**Where are the originals?** In the repository's Training_Set folder, under the actual class number and the filename shown in each image.

## 5. What we do about each defect, and how well it works

The pipeline **learns to live with** most defects; it repairs only two (background and contrast). Scores below are on **our own fake defects**, from the earlier evaluation on all 6,960 images. They show robustness to our damage, not to damage in general.

| Problem | Examples | What we do | How well it works today | Limit |
|---|---|---|---|---|
| **Background and framing** | <span class="panels"><img src="img/examples/abdallah-problem-background-1.png" width="84"> <img src="img/examples/abdallah-problem-background-2.png" width="84"> <img src="img/examples/abdallah-problem-background-3.png" width="84"></span> | **Repair:** cut a fixed 15% border. Training also sees 12% and 18% crops. | Fine on signs framed like ours. Shifted or resized signs: **63.3%**. | **Blind spot: centred signs only.** Crop copies change how much border is cut, never where the sign sits, so the model learns "the sign is in the centre". Only Speed 20 gets a small shift (4%). |
| **Darkness and weak contrast** | <span class="panels"><img src="img/examples/abdallah-problem-darkness-1.png" width="84"> <img src="img/examples/abdallah-problem-darkness-2.png" width="84"> <img src="img/examples/abdallah-problem-darkness-3.png" width="84"></span> | **Repair:** stretch the contrast. The "how red" map keeps the ring visible. | Dark **98.7%**, uneven light **99.3%**. | Cannot bring back detail that is gone. |
| **Glare and covered digits** | <span class="panels"><img src="img/examples/abdallah-problem-occlusion-1.png" width="84"> <img src="img/examples/abdallah-problem-occlusion-2.png" width="84"> <img src="img/examples/abdallah-problem-occlusion-3.png" width="84"></span> | **Train on it:** copies with glare, strips, dark patches and bars. | Glare **97.0%**, edge strip **99.3%**, dark patch over the centre **89%**. | A fully covered or pure-white digit cannot be read. Glare repair was tried and made things worse. |
| **Blur, noise and tiny signs** | <span class="panels"><img src="img/examples/abdallah-problem-blur-1.png" width="84"> <img src="img/examples/abdallah-problem-blur-2.png" width="84"> <img src="img/examples/abdallah-problem-blur-3.png" width="84"></span> | **Train on it:** blurred, noisy and "far away" copies. | Blur **98.3%**, noise **97.4%**. Heavily compressed images: **75.3%**. | **Memorising? No.** Damage is random per copy, and scoring uses signs never seen in training. Without the copies the damaged-image score drops from 0.975 to 0.936. But it only learns the damage we show it. |
| **Too few Speed 20 examples** | <span class="panels"><img src="img/examples/abdallah-problem-imbalance-1.png" width="84"> <img src="img/examples/abdallah-problem-imbalance-2.png" width="84"> <img src="img/examples/abdallah-problem-imbalance-3.png" width="84"></span> | Ten jittered copies per Speed 20 image. | Speed 20 recognised **86.11%** of the time. | Only 7 real Speed 20 signs exist. Copies add variety, not new signs. |
| **20 looks like 30** | <span class="panels"><img src="img/examples/abdallah-problem-similarity-1.png" width="84"> <img src="img/examples/abdallah-problem-similarity-2.png" width="84"> <img src="img/examples/abdallah-problem-similarity-3.png" width="84"></span> | The specialist on the left digit, plus the referee. | 20/30 mistakes cut from 47 to 32, then the referee from 43 to 37 overall. | Still **30 of the 38** validation mistakes. |

## 6. What we tried in each area, and what survived

Each row is one area where several options were tested against each other. **Kept** means it is in the pipeline today. **Rejected** means it was tested and left out. Numbers are mistakes out of 6,960 on unseen signs (lower is better) unless stated. These trials had **no locked test**: they used all 6,960 images.

| Area | Examples | Verdict | What won, with numbers | What lost |
|---|---|---|---|---|
| **Finding the sign** | <span class="panels"><img src="img/examples/abdallah-tech-localization-1.png" width="84"> <img src="img/examples/abdallah-tech-localization-2.png" width="84"> <img src="img/examples/abdallah-tech-localization-3.png" width="84"></span> | **Kept:** fixed 15% crop | Crop 8 / 10 / 12 / 15%: F1 0.977 / 0.977 / 0.980 / **0.984** | Cropping around the coloured blob: 0.949. Circle finder: 122 mistakes against 62. The found edge jumps between photos. |
| **Contrast** | <span class="panels"><img src="img/examples/abdallah-tech-contrast-1.png" width="84"> <img src="img/examples/abdallah-tech-contrast-2.png" width="84"> <img src="img/examples/abdallah-tech-contrast-3.png" width="84"></span> | **Kept:** simple contrast stretch | **68** mistakes | No stretch 85. Local contrast 70-80. Brightness curves 80-90. |
| **Image clean-up** | <span class="panels"><img src="img/examples/abdallah-tech-cleanup-1.png" width="84"> <img src="img/examples/abdallah-tech-cleanup-2.png" width="84"> <img src="img/examples/abdallah-tech-cleanup-3.png" width="84"></span> | **Rejected:** no filter is used | Doing nothing: **68** (later 62) | Median / bilateral / Gaussian filter: 81 / 73 / 78. Strong denoising: 177. Glare repair: 70. Filters also rub out thin digit strokes. |
| **Colour** | <span class="panels"><img src="img/examples/abdallah-tech-colour-1.png" width="84"> <img src="img/examples/abdallah-tech-colour-2.png" width="84"> <img src="img/examples/abdallah-tech-colour-3.png" width="84"></span> | **Kept:** the "how red" map | F1 0.984 to **0.989**; Speed 30 read as trucks 35 to 13 | Grey only: 136 mistakes. Other colour measures: 82-113. |
| **Shape and texture** | <span class="panels"><img src="img/examples/abdallah-tech-shape-1.png" width="84"> <img src="img/examples/abdallah-tech-shape-2.png" width="84"> <img src="img/examples/abdallah-tech-shape-3.png" width="84"></span> | **Kept:** edge directions and texture | Texture added: 68 to **57**. Signed directions: 48.3 to **42.7** on the full pipeline | Finer or coarser grids: 69-80. |
| **Keypoint methods** | <span class="panels"><img src="img/examples/abdallah-tech-keypoints-1.png" width="84"> <img src="img/examples/abdallah-tech-keypoints-2.png" width="84"> <img src="img/examples/abdallah-tech-keypoints-3.png" width="84"></span> | **Rejected** | Our edge features alone: **65** | Dense SIFT alone: 234. Bag of words: 820. |
| **Classifier** | <span class="panels"><img src="img/examples/abdallah-tech-classifier-1.png" width="84"> <img src="img/examples/abdallah-tech-classifier-2.png" width="84"> <img src="img/examples/abdallah-tech-classifier-3.png" width="84"></span> | **Kept:** RBF SVM | **68** mistakes | Polynomial SVM 73-75, logistic 135, boosting 163, k-NN 191, extra trees 208. See section 7: this comparison was not a fair one. |
| **Squeezing the numbers** | <span class="panels"><img src="img/examples/abdallah-tech-pca-1.png" width="84"> <img src="img/examples/abdallah-tech-pca-2.png" width="84"> <img src="img/examples/abdallah-tech-pca-3.png" width="84"></span> | **Kept:** 192 numbers | **55.5** mistakes, and a far smaller model | 128 numbers: 58. 96 / 384 / none: 74 / 71 / 74. |
| **20/30 specialist** | <span class="panels"><img src="img/examples/abdallah-tech-specialist-1.png" width="84"> <img src="img/examples/abdallah-tech-specialist-2.png" width="84"> <img src="img/examples/abdallah-tech-specialist-3.png" width="84"></span> | **Kept** | 20/30 mistakes 47 to **32** | A 3-way specialist (20 / 30 / trucks): 80 against 61. |
| **Pasting a real "2" into other signs** | <span class="panels"><img src="img/examples/abdallah-tech-transplant-1.png" width="84"> <img src="img/examples/abdallah-tech-transplant-2.png" width="84"> <img src="img/examples/abdallah-tech-transplant-3.png" width="84"></span> | **Rejected** | Without it: **32** | With it: 40-41. |
| **Voting between models, averaging crops** | <span class="panels"><img src="img/examples/abdallah-tech-ensemble-1.png" width="84"> <img src="img/examples/abdallah-tech-ensemble-2.png" width="84"> <img src="img/examples/abdallah-tech-ensemble-3.png" width="84"></span> | **Rejected** at prediction time | Extra crops are still used **in training** (63 to 58) | Best 3-model vote: 46 against 53, but it was the best of about 3,600 combinations, so the gain is unproven. Averaging 3 crops: no gain. |
| **Latest improvements** | <span class="panels"><img src="img/examples/abdallah-tech-latest-1.png" width="84"> <img src="img/examples/abdallah-tech-latest-2.png" width="84"> <img src="img/examples/abdallah-tech-latest-3.png" width="84"></span> | **Kept:** realistic damaged copies and the referee | Mistakes 43 to **35-40**; challenge score 0.886 to **0.894** | - |

## 7. How the other models were tested

<img class="big" src="img/abdallah-model-testing.png" width="960">

<img class="big" src="img/explain/10-testing-judge-1.png" width="860">

- Every other model sat **alone in Judge 1's chair**: same images, same numbers, same five folds by real sign. No specialist, no referee.
- **Not a fair fight yet.** Each model ran with one fixed setting. Only the RBF SVM had its settings searched.
- The first round used an older, smaller description of the sign (1,800 numbers, no texture), so k-NN's 191 was measured on weaker inputs.
- A forest went from 177 to 70 mistakes just by skipping the squeeze step. One shared recipe does not suit every model.
- The code for all these tests still exists, so they can be rerun and tuned.

<img class="big" src="img/explain/11-earlier-model-tests.png" width="860">

<img class="big" src="img/explain/12-testing-judge-2.png" width="860">

<img class="big" src="img/explain/13-todays-check-vs-screening.png" width="860">

## 8. Main limits

- **20 against 30 is the main problem:** 30 of the 38 validation mistakes. Only **86.11%** of validation Speed 20 images were recognised.
- All mistake images are small: their shorter side is **26-43 pixels**. Some digits are covered; others still look readable.
- The test contains only **one real Speed 20 sign** (30 photos), so its strong score does not mean this class is solved.
- **The locked test is not truly unseen.** Its 47 signs took part in the earlier experiments (about 205 variants on all 6,960 images), before the test was locked.
- **The model assumes a centred sign.** Shifted or resized signs: 63.3%.
- The visible defects may explain mistakes, but we have not proved each cause.
- We do not know how the TA's test images are framed or damaged.

# Part 2 - Where to go

## 9. The agreed plan

1. **Build three sets.**
    - **Locked test, chosen by rule, not at random:** whole real signs the model never trains on, every class, many damaged photos, more Speed 20 than today. Saved as a list, then locked.
    - **Folds:** made again from what is left, by real sign. Saved as a list.
    - **Outside test:** extra photos of our five signs from the internet, both clean and with drawn damage.
2. **Run the folds for every model and every technique, from the start again.** Each records its average score, its spread between folds, and its score per kind of damage.
3. **Train each candidate on all the folds together.**
4. **Score each candidate on the locked test and on the outside test,** so every one has its full set of numbers.
5. **Choose, with each set doing one job.**

| Set | Its job | Who it decides between |
|---|---|---|
| Folds | Cut everything down to a short list of 3 to 5 | Every model and technique |
| Locked test | Pick the winner | The short list only |
| Outside test | Give the honest final number | Nobody: it reports, it never chooses |

The choosing rule is written down **before** any test score is looked at. If test scores picked the winner out of many candidates, the winner's score would be partly luck, and no trustworthy number would be left.

## 10. Ideas waiting to be carried out

| # | Idea | What it gives | Status |
|---|---|---|---|
| 1 | **Off-centre signs.** Build a mildly and an extremely off-centre test, then retrain with crop 15% / 8% / none, with and without corner copies. Record exactly how empty areas are filled in training and in testing. | The real size of the centring problem, and whether a fix costs anything on normal images | Not started |
| 2 | **One chosen locked test and one fixed fold list** for every model, with a score per kind of damage. Other models rerun and tuned. | A fair comparison of models and techniques | Not started |
| 3 | **Outside test set.** First a deep analysis of how the TA damaged our images; then draw the same damage, medium to high, on the extra photos; keep the clean ones too. Report whether the signs are centred and how many real signs there are. | The only score nobody has practised on | Not started; needs a download |
| 4 | **Search for every dataset containing our five signs.** If only the German dataset does, idea 3 goes ahead. | Certainty about where hidden test images can come from | Not started |

**Open questions**

- How much "from the start" covers: all of the roughly 205 old trials, or every model plus the main technique choices.
- How many of the 7 real Speed 20 signs go into the locked test.
- Whether the project brief allows outside photos for testing.

# Appendix

## A. Pipeline critique (brief)

Measured findings and possible risks from both Claude reviews and our checks. Proposed fixes still need testing. Figures refer to the earlier evaluation on all 6,960 images, not the locked test. Images illustrate mechanisms; they do not prove the suggested fixes.

| # | Finding | Suggested action | Examples |
|---|---|---|---|
| 1 | 15% cropping can cut off corner signs. | Compare smaller crops; retrain all stages for each setting. | <img src="img/critique/critique-crop.png" width="330"><br><img src="img/critique/critique-b-crop.png" width="330"> |
| 2 | Fixed digit windows miss shifted digits. | Test position augmentation; retry alignment only against its previously failed baselines. | <img src="img/critique/critique-windows.png" width="330"><br><img src="img/critique/critique-b-windows.png" width="330"> |
| 3 | HOG depends on edge positions within its grid. | Train every class with shifts, rotation and scale variation. | <img src="img/critique/critique-hog.png" width="330"><br><img src="img/critique/critique-b-hog.png" width="330"> |
| 4 | Noise and blur change LBP patterns; LBP nevertheless improved validation. | Compare with/without LBP on damaged images before changing it. | <img src="img/critique/critique-lbp.png" width="330"><br><img src="img/critique/critique-b-lbp.png" width="330"> |
| 5 | Colour loss weakens redness; its role in JPEG errors remains unproven. | Keep gray features; inspect per-defect, per-class errors. | <img src="img/critique/critique-redness.png" width="330"><br><img src="img/critique/critique-b-redness.png" width="330"> |
| 6 | Pixel thumbnails change strongly with alignment. | Compare removing thumbnails and improving alignment. | <img src="img/critique/critique-thumbnails.png" width="330"><br><img src="img/critique/critique-b-thumbnails.png" width="330"> |
| 7 | PCA 192 was supported by experiments; no fault was demonstrated. | Keep it unless a repeatable comparison improves rare-class performance. | <img src="img/critique/critique-pca.png" width="330"><br><img src="img/critique/critique-b-pca.png" width="330"> |
| 8 | Only seven independent Speed 20 signs; challenge recall was 51.4%. | Report per-sign uncertainty; augmented copies are not new signs. | <img src="img/critique/critique-rare.png" width="330"><br><img src="img/critique/critique-b-rare.png" width="330"> |
| 9 | Only Speed 20 gets geometric jitter; synthetic border cues are a possible bias. | Compare balanced geometric augmentation across classes using a matched copy budget. | <img src="img/critique/critique-rare.png" width="330"><br><img src="img/critique/critique-b-rare.png" width="330"> |
| 10 | 12%/18% crops stay centred; crop averaging showed no gain. | Add translation coverage; do not assume more centred views solve shifting. | <img src="img/critique/critique-crop.png" width="330"><br><img src="img/critique/critique-b-crop.png" width="330"> |
| 11 | Shift/scale accuracy is 63.3%; translation, scale, border filling and clipping were mixed. | Test each factor separately before blaming the crop alone. | <img src="img/critique/critique-robustness.png" width="330"><br><img src="img/critique/critique-b-robustness.png" width="330"> |
| 12 | Heavy JPEG accuracy is 75.3%; false straight-sign predictions also increase under challenge. | Inspect JPEG-specific confusion; test compression augmentation with a different encoder. | <img src="img/critique/critique-robustness.png" width="330"><br><img src="img/critique/critique-b-robustness.png" width="330"> |
| 13 | 34/38 errors are early frames; size, blur and defects are confounded. Some digits remain readable. | Break down errors by size/defect; use a blind readability check before declaring information lost. | <img src="img/critique/critique-thumbnails.png" width="330"><br><img src="img/critique/critique-b-thumbnails.png" width="330"> |
| 14 | Hard routing leaves 612/726 challenge errors outside the combiner’s repairable 20/30 swaps. | Measure routing first; test cautious top-two routing and non-speed false alarms. | <img src="img/critique/critique-routing.png" width="330"><br><img src="img/critique/critique-b-routing.png" width="330"> |
| 15 | Combiner margins may shift between smaller inner-fold models and the final refit. | Check score calibration on grouped held-out signs; margins are not probabilities. | <img src="img/critique/critique-pca.png" width="330"><br><img src="img/critique/critique-b-pca.png" width="330"> |
| 16 | Class mix affects precision and weighted F1; pure prior shift alone preserves fixed per-class recall. | Report macro F1 and each class’s recall; test prior sensitivity without claiming recall must fall. | <img src="img/critique/critique-metrics.png" width="330"><br><img src="img/critique/critique-b-metrics.png" width="330"> |
| 17 | About 205 variants reused 232 signs; new shuffles test stability, not independent generalization. | Freeze selection rules and use genuinely blind signs when permitted. | <img src="img/critique/critique-validation.png" width="330"><br><img src="img/critique/critique-b-validation.png" width="330"> |
| 18 | Stress shares training generators; challenge reuses signs, has an artificial defect mix and influenced selection. | Reserve fresh conditions once; synthetic F1 cannot predict the hidden score. | <img src="img/critique/critique-validation.png" width="330"><br><img src="img/critique/critique-b-validation.png" width="330"> |
| 19 | No direct leakage was found; perfect training fit alone does not prove harmful overfitting. | Keep track exclusions and nested scaler/PCA/SVM/combiner fitting intact. | <img src="img/critique/critique-validation.png" width="330"><br><img src="img/critique/critique-b-validation.png" width="330"> |
| 20 | The strong holdout test covers 47 signs, only one Speed 20 sign; these images appeared in earlier research. | Treat it as held out from this fit, not historically unseen data. | <img src="img/critique/critique-artifact.png" width="330"><br><img src="img/critique/critique-b-artifact.png" width="330"> |
| 21 | Whole street scenes need localization, but their presence in hidden inputs is unconfirmed. | Confirm the input contract before adding a sign detector. | <img src="img/critique/critique-scene.png" width="330"><br><img src="img/critique/critique-b-scene.png" width="330"> |
| 22 | Root predict.py runs another pipeline. Model files exist, so a zero score was not established. | Connect the intended model and count fallback-to-30 errors instead of hiding failures. | <img src="img/critique/critique-entrypoint.png" width="330"><br><img src="img/critique/critique-b-entrypoint.png" width="330"> |
| 23 | Root NumPy/OpenCV pins differ from the trained versions; compatibility is unverified. | Use tested pins and smoke-test the exact grading command in a clean environment. | <img src="img/critique/critique-entrypoint.png" width="330"><br><img src="img/critique/critique-b-entrypoint.png" width="330"> |
| 24 | The current 80% model is valid for evaluation; it contains six of seven Speed 20 signs. | Keep it separate from the deliberately chosen final submission refit. | <img src="img/critique/critique-artifact.png" width="330"><br><img src="img/critique/critique-b-artifact.png" width="330"> |
| 25 | Small gains may reflect random variation or trade one condition/class against another. | Use the same grouped folds, matched budgets and track-level uncertainty; check a frozen reserve once. | <img src="img/critique/critique-metrics.png" width="330"><br><img src="img/critique/critique-b-metrics.png" width="330"> |

## B. Brief terms

- **HOG:** counts edge directions to describe shapes and digits.
- **LBP:** compares neighbouring pixels to describe local texture.
- **PCA:** squeezes many numbers into fewer; here each judge keeps 192.
- **SVM:** learns boundaries between sign classes from those numbers.
- **Copies (augmentation):** modified training pictures, not new real signs.
- **Real sign (track):** one physical sign and its 30 photos; they stay together in every split.
- **Fold:** one round of "train on four groups, check on the fifth".
- **Weighted / macro F1:** combine precision and recall; weight classes by image count / equally.

## C. Abdallah folder: quick guide

| Folder | Contains |
|---|---|
| `pipeline/` | Final preprocessing, features, classifier and training helpers. |
| `research/` | Experimental alternatives and evaluation scripts; unused during prediction. |
| `research/results/` | Experiment scores and per-image predictions. |
| `Docs/` | Full explanation (`agents.md`), this note, the ideas list and pipeline pictures. |
| `Docs/img/` | Figures: `explain/` holds the 13 connected sketches, `examples/` the example panels, `critique/` the critique examples. |

**Main files:** `train.py` splits by real sign, runs the folds, scores the locked test and saves the model. `predict.py` loads `model.joblib`, classifies the images and writes the results file.
