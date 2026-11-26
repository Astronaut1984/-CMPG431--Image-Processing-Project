**1. Judge 2: one final six-setting round is justified; these are best observed settings, not established optima.**

- **SVM, LA/A/no class weights:** `(PCA,C,gmult)` = **(128,1,1), (96,1,0.5), (96,0.3,1)**. These test the improving PCA boundary, the promising lower gamma, and stronger regularization.
- **QDA, LA+ink/B/original priors:** `(PCA,reg)` = **(48,0.5), (32,0.3), (32,0.7)**. The winning feature representation has not received its own local tuning.
- **MLP:** stop; retain **D/SP32/h32/alpha3**. LA variants provide no reason to expand this family.
- Run these six on all 25 folds. Evaluate each as a single replacement in the fixed round-3 pipeline; standalone minima need not produce the best combination. Stop afterward.

**2. Keep the flat logistic combiner as the reference.**

- Pipeline stack **96 versus mean 106** supports retaining learned weights. Standalone mean **52 versus stack 55** concerns different inputs; moreover, standalone stack uses **C=0.1**, pipeline stack **C=1**.
- Pre-register **four variants, including baseline**, with round-3 specialists, templates, standardization, and caps fixed:
  1. Current five inputs, **C=1**.
  2. Same inputs, **C=0.1**.
  3. Same inputs, **C=10**.
  4. Remove judge-1’s pair input, retain the three specialists and templates, **C=1**.
- Do not add the calibrated vote as another input this round. It duplicates existing evidence and requires additional grouped cross-fitting to train the higher-level combiner cleanly.
- Keep **9.21** fixed; do not tune separate member caps. It is a defensible robustness heuristic, not a derived confidence bound. Regularized sigmoid calibration on grouped OOF predictions is principled and already present; I see no evidence establishing a better transform here. [Calibration documentation](https://scikit-learn.org/stable/modules/calibration.html)
- **Verified:** `scores_of` stores the OVO column; `pair_diff` reverses its sign consistently; probability-derived inputs are capped before fitting.
- **Correction to the precision claim:** [free.py](</G:/Study/CMP31/Image Processing/Project/-CMPG431--Image-Processing-Project/Abdallah/Techniques/free.py:347>) still rounds scores at lines **347,389,442,449**. These now round *log probabilities*, avoiding the old probability saturation, but storage is not literally full precision.
- [stack.py](</G:/Study/CMP31/Image Processing/Project/-CMPG431--Image-Processing-Project/Abdallah/Techniques/stack.py:116>) still hard-codes mean calibrators to **C=1**. Cache hashes also omit code changes and CAP; version affected results when changing either.

**3. Judge 1: broaden coverage before expanding its grids.**

- Run the existing `r1_s1` grids directly on **25 folds** for RBF SVM, logistic, ordinary/χ² linear SVM, kNN, LDA, QDA, GNB, MLP, and **RF/ET on T/Tp**.
- Use the **five-fold screen first** for HGB, CatBoost, and **RF/ET on full HOG**. Preserve the existing feature/policy distinctions; these are runtime accommodations, not controlled family comparisons.
- For each screened family, promote at most **two** settings: lowest outside-pair errors and lowest total errors, using the next outside-pair candidate if identical. Confirm both on 25 folds.
- For direct-25 families, use the same two-candidate rule for pipeline evaluation; always retain shipped judge 1.
- Freeze judge 2 at **round-3 best three plus templates**, and initially freeze combiner **C=1**. Generate each judge-1 finalist’s grouped three-fold inner OOF scores and **refit the combiner separately for that candidate**.
- Select by **complete-pipeline photo errors**, then macro F1 on ties; report outside-pair errors, both swap directions, paired fixes/regressions, per-split results, and physical-sign sensitivity.
- The current 50 outside-pair mistakes are a useful target, not a fixed floor after replacing judge 1. Check routing losses explicitly.

**4. Report wording and final test**

> “The 25-fold results are development estimates used repeatedly to select representations, hyperparameters, ensemble members, and score handling, including retaining the confidence cap after inspecting results. They are therefore subject to selection optimism. Photos and physical signs recur across splits; neither 25 folds nor 9,750 scorings represent independent observations.”

This qualification follows established evidence on model-selection bias. [Cawley and Talbot](https://www.jmlr.org/beta/papers/v11/cawley10a.html)

Freeze the complete pipeline, then evaluate once on genuinely untouched physical signs excluded from **every development split**. The old locked set cannot automatically qualify: its **0_00003** sign already appears in your development diagnostics. Use new signs if necessary, compare the frozen baseline and candidate, and report uncertainty clustered by physical sign.

**What I did:** reviewed both prior critiques and the requested code; specified six judge-2 settings, four pipeline variants, and judge-1/final-test protocols. No files changed.