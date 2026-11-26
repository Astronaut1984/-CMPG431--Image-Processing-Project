**Use all 25 folds for development, keep SVM/QDA/MLP, and judge progress through the complete pipeline.** The code also reveals a material mismatch in judge 1’s score.

**1. Selection and bias guard**
- Yes: replace the five-fold screen with all 25 folds. Six Speed-20 sign-folds were too little coverage for reliable screening.
- Pre-register the **24 candidates below and three pipeline specifications**; run this bounded round once.
- Rank by pooled photo errors; report both directions, each split’s total, and errors by physical sign. Use median split performance as a diagnostic.
- For robustness, omit each Speed-20 physical sign’s validation observations across all splits and recompute candidate-versus-reference differences.
- Holding out an already inspected split now cannot create clean confirmation. Neither median ranking nor 25-fold coverage removes selection bias.
- Freeze the choice before a genuinely untouched, sign-disjoint final evaluation. Check disjointness across *all* development splits; a split’s own test exclusion alone is insufficient.

**2. Exact round-3 candidates: eight per family, including feature probes**
`LA=lefthog+anchor`; `Pk=std→PCA(k)`; `SPk=Pk→std`. These are bounded hypotheses.
All SVM rows use A and explicit `class_weight=None`; QDA uses B/original-photo priors; MLP uses A.

| Family | Five LA settings | Three feature substitutions, completing eight |
|---|---|---|
| SVM | `(PCA,C,gmult)` = `(64,1,1)`, `(64,3,1)`, `(64,1,0.5)`, `(32,1,1)`, `(96,1,1)` | `anchor`, `LA+ink`, `LA+struct`, each P64/C1/gmult1 |
| QDA | `(PCA,reg)` = `(16,0.5)`, `(32,0.3)`, `(32,0.5)`, `(32,0.7)`, `(48,0.5)` | Same three substitutions, each P32/reg0.5 |
| MLP | `(SP size,hidden,alpha)` = `(32,32,1)`, `(32,32,3)`, `(32,32,10)`, `(32,64,3)`, `(64,32,3)` | Same three substitutions, each SP32/hidden32/alpha3 |

- Dimensions: anchor **1,548**; LA **1,980**; LA+ink **2,172**; LA+struct **2,063**.
- **`+ink` duplicates the thumbnail already inside anchor.** Treat it as deliberate feature reweighting, not additional information.
- Keep cached svmF, svmLA, qdaLA and D-MLP as fixed references. Do not assume LA improves MLP.
- Stop further judge-2 grids for HGB, logistic, MDA, CatBoost, ET, RF, linear SVM, LDA, GNB and kNN; stop dsift+struct.
- Stop B-policy probes for SVM/MLP and post-PCA standardization for QDA this round.

**3. Pipeline vote design**
- Keep the **three-specialist calibrated mean** as the standalone reference: svmLA + qdaLA + current D/SP32/h32/alpha3 MLP.
- Do not expand to five specialists: the supplied results show no benefit.
- For deployment selection, use **one flat logistic combiner**, with judge 1 and templates as separate inputs.
- Compare exactly three specifications: **F reference**, **svmLA replacement**, **three-specialist replacement**.
- Each includes judge 1 and templates: respectively **3, 3 and 5 scalar inputs**. Keep logistic C=1, standardization and inner folds identical across them.
- Prefer this flat fit over placing a fitted specialist stack beneath another stack. The standalone mean’s 50 errors does not establish which pipeline wins.
- Require paired improvement over F under the same protocol; report total pipeline errors, pair swaps and both directions.

**4. Code findings affecting fairness**
- **Critical:** [stack.py:79](Techniques/stack.py:79) subtracts judge 1’s default **OVR class scores**. Shipped [classifier.py:33](pipeline/classifier.py:33) and winner machinery use the actual **20-versus-30 OVO margin**. These are different signals, beyond a sign reversal. Save that OVO margin for outer and inner predictions before treating the queued run as faithful to F.
- [stack.py:95](Techniques/stack.py:95): “mean” fits standardized per-member logistic calibrators with **C=1**, ignoring the spec’s C; “stack” uses the supplied C. Thus 50 versus 55 compares different learned calibration/regularization procedures, not merely averaging versus weighting.
- [free.py:339](Techniques/free.py:339) uses **three** grouped inner folds; [full.py](Techniques/full.py) uses **five**, and its combiner receives unstandardized scores. Re-evaluate F under the new common protocol before attributing gains to specialists.
- [free.py:324](Techniques/free.py:324) rounds scores to four decimals; [stack.py:73](Techniques/stack.py:73) clips probabilities before logit conversion. This loses confidence resolution for QDA/MLP. Prefer full-precision binary log-odds throughout, retaining numerical clipping.
- `vote_fold` aligns inner photo IDs but assumes identical outer ordering. Current generation appears consistent; assert that ordering before combining.
- Cache hashes omit code/data versions: changed score extraction or feature definitions require new result identities.
- Training augmentation and learned preprocessing follow training-group boundaries in the inspected paths; I found no outer-validation leakage there.

**What I did:** reviewed the requested code and round-1 answer; specified bounded grids, selection safeguards and pipeline comparisons. No files changed.