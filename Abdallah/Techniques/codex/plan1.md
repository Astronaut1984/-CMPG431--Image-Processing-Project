The workspace is read-only, so I couldn’t save an output file. Here is the proposed plan.

Use **five fixed splits × five grouped folds**, identical for every candidate. Re-run both shipped and exploration baselines in this harness; treat 22.5 versus 36.4 as historical evidence pending nested confirmation.
S: originals only; record total errors and all errors except direct 20↔30 swaps. P: validate on true 20/30 photos; record both error directions.

Evaluate these families in priority order. **R = under-tuned retry**, not a claim that its previous failure was caused solely by defaults.

| # | Family / screen | Concrete tuning grid |
|---|---|---|
| 1 | Anchor extraction refinement — P | Black-hat kernel {9,13,17}; zero-match acceptance {0.20,0.28,0.40}; position penalty {0,0.002,0.008}; retain fixed-window fallback. |
| 2 | Robust track templates — P | Discard worst {0,2,4} of 12 tiles; shift radius {0,1,2} thumbnail pixels; template blur sigma {0,0.6,1.2}; compare against current matcher. |
| 3 | Separate PCA per feature block — S/P | Components/block {32,64,128}; L2-normalise blocks; relative auxiliary-block weights {0.5,1,2}; **apply weights after scaling**, otherwise StandardScaler cancels them. |
| 4 | Histogram-specific kernels — S/P | On nonnegative HOG/LBP: Nyström χ² landmarks {128,256,512}; gamma {0.25,1,4}/training-median χ² distance; linear-SVM C {0.1,1,10,100}. Fit landmarks inside folds; no PCA before kernel. |
| 5 | Regularised within-class metric — S/P, R | PCA {64,128,192}; covariance ridge {0.1,1,10} times mean eigenvalue; RBF C {1,10,100}, gamma multiplier {0.25,1,4}. |
| 6 | Shrinkage LDA → kNN — S, R | PCA {32,64,128,192}; LDA shrinkage {0.01,0.1,0.5,auto}, solver eigen; k {1,3,5,11,21}; uniform/distance weighting; L1/L2 distance. Also score LDA directly. |
| 7 | Regularised logistic / linear SVM — S/P, R | PCA {96,192,384,none}; C {0.001,0.01,0.1,1,10,100}; class weights {none,balanced}; standardise projected coordinates. |
| 8 | Spatial Gabor — S/P, R | Wavelength banks {(3,5),(5,8),(6,10)}; orientations {4,8}; pooling grids {2×2,4×4}; magnitude versus quadrature energy; standalone and added block. |
| 9 | Noise/blur-resistant texture — S/P, R | LTP thresholds {2,5,10}, radius {1,2}; LPQ windows {3,5,7,9}; grids {2,4}; replace LBP first, then test complementary addition. |
| 10 | RF / ExtraTrees on native features — S/P, R | **No PCA**; 400 trees; max_features {sqrt,0.1,0.3}; min_samples_leaf {1,3,8}; depth {16,32,None}; weights {none,balanced}. |
| 11 | CatBoost — S/P | Native features versus PCA192; depth {4,6,8}; paired (iterations,learning_rate) {(300,0.1),(800,0.03)}; l2_leaf_reg {3,10,30}; rsm {0.3,0.7}; CPU, eight threads. |
| 12 | Robust patch specialists — P, R | Patch sizes {12,16}, half-patch stride; local logistic C {0.01,0.1,1,10}; aggregation {mean,median,20%-trimmed mean}; compare with learned score fusion. |
| 13 | Dense RootSIFT / DAISY — P first, R/new | Aligned digit; RootSIFT patch {12,16,24}, step {8,12}; DAISY radius {8,12}, step {4,8}; preserve spatial order; PCA {64,128,192}. |
| 14 | Polynomial SVM — S/P, R | PCA {96,192,384}; degree {2,3}; C {0.1,1,10,100}; gamma multiplier {0.1,1,10}; coef0 {0,1}. |
| 15 | Supervised feature selection — S/P | Fold-local ANOVA top-k {256,512,1024,2048}; compare no PCA versus PCA192 afterward; linear and RBF SVM. |

For RBF descriptor families, jointly revisit **C {1,10,100} and gamma {0.25,1,4} × scale**; do not impose PCA192 universally.
Search representation and classifier settings in stages, then refine their joint neighbourhood; every scored configuration gets all 25 folds. Predeclare budgets and extend grids only when winners hit boundaries.
The strongest default-recipe retries are logistic, LDA/kNN, Gabor and LTP/LPQ. RF already improved **177→70** without PCA but still had **24 outside-pair errors versus 13**: worthwhile, lower priority.
Do not prioritise unchanged denoisers, unconditional inpainting, digit transplants, coarse BoW/VLAD or another fixed hard vote.

Cheap combinations using cached scores:

- Keep the exploration ensemble fixed as reference; add **one** new opinion at a time, chosen for complementary grouped errors.
- Compare equal-weight calibrated probability averaging with L2-logistic stacking, combiner C {0.01,0.1,1,10}; standardise margins inside training only.
- Cap learned ensembles at 2–4 opinions. For S, align five-class score columns; for P, orient every margin positive toward Speed30.
- Test one reliability extension: score interactions with {log image size, zero-match confidence}; strong regularisation, no tree-based meta-model.
- Revisit the 30/truck referee only after full confirmation; its historical 0.07-error improvement does not justify adoption by itself.

Keep selection honest:

- **Nested stacking is essential:** outer fold f must be absent from models generating *every* meta-training score. Other folds’ ordinary OOF scores can contain information from f.
- Use the existing nested pair path; nest the full evaluator too. Refit the reference identically before interpreting the exploration gain.
- Fit scalers, PCA, LDA, selectors, codebooks, templates, calibration and thresholds inside training folds; copies inherit their source track. Use class-qualified track IDs.
- Check each fold contains Speed20; seven tracks provide very limited independent evidence. Inner fold count must respect the remaining minority tracks.
- S/P are screening proxies: restore the full augmentation recipe for finalists and measure actual routing, full weighted F1, total errors and Speed20 recall.
- Predeclare promotion rules and at most three finalists; retain simpler models for small, unstable gains. Report paired per-track error changes and track-bootstrap uncertainty.
- Five overlapping splits are **not five independent datasets**. Reserve unseen tracks for one final assessment, or use nested selection; fresh shuffles alone cannot remove historical selection bias.
- Do not use test/outside/challenge scores to choose candidates. Disable automatic test scoring in the search workflow.
- Run one fit at a time; cache float32 features/projections and margins, cap SVM cache at 64–128 MB, and fingerprint caches with exact features, grids, crops and split IDs.

Implementation references: [kernel approximation](https://scikit-learn.org/stable/modules/kernel_approximation.html), [LDA constraints](https://scikit-learn.org/stable/modules/generated/sklearn.discriminant_analysis.LinearDiscriminantAnalysis.html), [CatBoost tuning](https://catboost.ai/docs/en/concepts/parameter-tuning), [nested model selection](https://scikit-learn.org/stable/auto_examples/model_selection/plot_nested_cross_validation_iris.html).

Reviewed the requested files and relevant evaluator code; produced a prioritised search plan. No files changed.