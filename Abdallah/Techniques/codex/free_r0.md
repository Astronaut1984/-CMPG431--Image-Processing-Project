You are the critic and co-designer for a FREE model search (classical ML, no deep CNNs) on a 5-class traffic-sign task.
Do NOT take older project notes (Docs/agents.md, research/, exploration/) as truth: they were tuned around one RBF SVM and may bias you.
You may read code for facts only: pipeline/features.py, pipeline/images.py, pipeline/augment.py, Techniques/feats.py, Techniques/screen.py, Techniques/full.py, exploration/opinions.py.

Data: 6,960 GTSRB crops (15..250 px, mostly 30-60 px) of 232 physical signs; classes 0 Speed20 (270 photos, 7 signs), 1 Speed30 (2,160), 2 NoTrucks (1,860),
3 Priority (1,290), 4 GoStraight (1,140). Most photos carry damage (glare, blur, occlusion, dark, small). Evaluation: 5 splits x grouped 5-fold CV
(signs never cross folds), plus later a split test and an outside GTSRB test (2,250 clean + 2,250 damaged).
Pipeline shape: judge 1 = 5-class model; judge 2 = Speed20 vs Speed30 re-decision for photos judge 1 calls 20 or 30, combined by a logistic "combiner"
fitted on inner out-of-fold scores. Training copies: Speed20 jitter x10, 1 synthetic-defect copy each, 12%/18% crop copies.
Current best: judge 1 = RBF SVM on HOG(gray eq)+HOG(redness)+LBP (4,544 numbers, PCA192); judge 2 = RBF SVM on digit HOG/thumbnails + "anchored" left digit
(1,548) + an occlusion-tolerant digit template matcher as 3rd combiner input. Fold mistakes ~22 per split (of ~5,600), of which ~11 Speed20<->30, ~7 Speed30->20/others.

Facts from one fold (4,650 train originals, 1,260 val; total mistakes incl. 20<->30 swaps): HistGradientBoosting on all 4,544 raw numbers 17 (393 s CPU);
CatBoost GPU depth8 1000 it raw 23 (261 s on an RTX 4060); CatBoost on PCA384 34 (27 s); RF raw sqrt 34 (14 s); ExtraTrees raw 41 (5 s); RF on PCA 64;
logistic (PCA384, C=0.001) 16; LDA+15NN 17; RBF SVM 21-24. Earlier: kNN on PCA very bad (>100 per split); MLP(256) on PCA192 ~60 per split.
Machine: 20 threads (use 8), ~3 GB free RAM, RTX 4060 8 GB (CatBoost GPU works; no torch/lightgbm/xgboost). Fits must be cheap enough for ~25 folds.

TASK: for EACH model family below, design ITS OWN best environment: which preprocessing, which feature set (from a menu you may extend with concrete,
cheap-to-compute descriptors), scaling/projection, class weighting, and a tuning grid of <= 12 settings for a first round (tuned on 5 folds = fold 1 of
each split; best 2 confirmed on all 25 folds). Families: logistic regression, linear SVM, RBF SVM, kNN, (shrinkage) LDA/QDA, Gaussian NB (only if you see a
sensible variant), random forest, extra trees, HistGradientBoosting, CatBoost (GPU), MLP (sklearn), and any classical family you think is missing.
Also: (a) the same for judge 2 (Speed20 vs Speed30 only, ~2,430 originals + ~4,500 copies; features may be digit-zoomed), (b) which VOTES/ensembles to try
(soft vote of probabilities, combiner with more opinions) and how to keep them honest (nested), (c) for trees, compact feature blocks (pooled HOG with big
cells, colour histograms, moments, small thumbnails) vs raw 4,544. Keep each family's design to a few lines; total <= 80 lines. Be concrete (numbers).
