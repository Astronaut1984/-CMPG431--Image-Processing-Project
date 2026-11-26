**Promote QDA, MLP, SVM, HGB and logistic now; keep QDA+logistic as the ensemble reference.** Their small differences need broader confirmation before more tuning.
I verified all 13 family minima and the three reported vote results against saved JSON. Other directional counts and timings below remain your supplied measurements.

Two corrections to my round-0 design: **D is 5,808**, and implemented `lefthog+lbpleft` is **668**, without anchored HOG.
Saved jobs explicitly disable weighting except the marked balanced SVM rows; the constructor defaults did **not** silently affect these jobs.
Preparation and copies follow training-group boundaries in the inspected code. I did not verify imported anchor/template construction.

`Z=std`, `Pk=Z→PCA(k)`, `SPk=Pk→std`; Cartesian products unless stated. Keep unspecified parameters unchanged.
**All proposed improvements are guesses. Feature probes below must replace grid settings, keeping each family at ≤8.**

| Family | Environment fairness and exact correction | Round-2 settings |
|---|---|---|
| **QDA** | Fair: B, original-photo priors, low-dimensional PCA. Shrinkage depends on coordinate scale; test post-PCA standardization explicitly. | D/B: `P{32,48,64} × reg{0.3,0.5}`, orig priors: **6**; plus `P32/reg0.9/equal` and `SP32/reg0.5/orig`: **8 total**. |
| **MLP** | Fair: SP32/SP64, A, no added weighting, fixed epochs without random-row early stopping. Preserve SP32 as the centre. | D/SP32/A: hidden `{32,64}` × alpha `{0.3,1,3}`: **6**; plus B/hidden64/alpha `{1,3}`: **8 total**. |
| **SVM** | Fair; A plus no weighting is the right primary comparison. Balanced P192 is a reference, not the tuning centre. | D/P64/A: `C{0.3,1,3} × gmult{0.3,1}`: **6**; plus B/C1/gmult `{0.3,1}`: **8 total**. |
| **HGB** | Fair: raw D/Q, no weights. More iterations helped; retain 15 leaves before expanding complexity. | D/raw: policy `{A,B}` × iterations `{300,500}` × L2 `{1,10}`; leaves15: **8**. |
| **Logistic** | Fair: SP64 works substantially better than full D; no reason to add balanced weighting to A. | D/A: `SP{48,64} × C{1,3,10}`: **6**; plus D/SP64/B/C `{1,3}`: **8 total**. |
| **MDA** | Legitimate but shallow search. SP32 makes diagonal regularization interpretable in standardized coordinates; its `reg` is not QDA’s shrinkage coefficient. | D/B/orig priors: `SP{32,48} × reg{0.03,0.1,0.3,1}`, k2/full covariance: **8**. Drop k3 for now. |
| **CatBoost** | Fair raw features and no automatic weights. Q nearly matches D at lower cost; probe stronger regularization and policy B. | A/raw: Q/depth `{2,3}` × L2 `{15,40}`: **4**; D/depth3/L2 `{15,40}`: **2**; B/Q and B/D, depth3/L2=15: **8 total**. |
| **Extra trees** | Fair; D’s 0.2 substitution limits the claim about larger feature fractions, but Q is already the better, cheaper lead. | Q/raw: policy `{A,B}` × leaf `{1,3,5,8}`; 400 trees, sqrt, no bootstrap/weights: **8**. |
| **Linear SVM** | Fair standardization and histogram mapping; corrected 668-feature size above. Weighting was explored. | **Done**; retain the 33-error χ² model for one calibrated complementarity probe. |
| **LDA** | Fair B/shrinkage/original priors. Equal priors mainly move the operating point; their poor totals do not establish worse representation. | **Done**; calibrate the 31-error P16 model once before considering it for votes. |
| **Gaussian NB** | Fair PCA-space diagonal model, B/original priors; post-PCA scaling is legitimate. | **Drop**: 39 errors and little evidence to justify another grid. |
| **kNN** | Fair originals-only neighbourhoods; whitening, normalization and supervised projection were explored. | **Drop**: 46 errors; avoid augmentation copies filling neighbourhoods. |
| **Random forest** | Fair raw D/Q and no weights. D/0.5 remains untested, but its cost does not justify rescuing this family now. | **Drop**: best 37 errors. |

A/B differences confound family comparisons; the targeted B probes above test whether rare-class jitter helps the strongest discriminative models.
For Gaussian families, original priors correct class frequencies, **not** augmentation-induced changes in class means/covariances.

Cheap feature substitutions worth trying:
- **`lefthog+anchor`: 1,980** features, preserving fixed and aligned views while removing much of D. Try QDA/P32, MLP/SP32 or SVM/P64.
- **`Q+lbpleft`: 943** features. Try raw HGB first, then ET or CatBoost; it adds texture to Q’s existing shape measurements.
- **Dense RootSIFT + struct: 851** features—768+83, both functions present in `opinions.py`, requiring registration. One SVM/P64 probe is enough initially.
- Prioritize the first two; none has measured superiority here.

For votes, use the current best settings initially and compare **actual paired errors**, not just directional totals:
1. Confirm **QDA+logistic mean and stack**, both 15 [12/3]; identical totals do not prove identical predictions.
2. Try calibrated equal means of **QDA+MLP**, **QDA+SVM**, and **QDA+HGB**.
3. Try **QDA+logistic+MLP** and **QDA+logistic+HGB** as equal means and standardized-score logistic stacks, fixed `C=0.1`.
4. ET’s 29 [29/0] makes it a possible conservative opinion: test **QDA+logistic+ET** once; retain only if it corrects paired errors.
5. Use grouped three-fold inner OOF originals for calibration/stack fitting, original frequencies, no class weights, and outer-training-only preprocessing.
6. Keep weights fixed initially. Selecting weights, members or thresholds requires deeper grouped validation; fitting stack coefficients alone uses the existing inner OOF protocol.

**Yes—confirm earlier on all 25 folds.** Start with current QDA **2**, MLP **2**, SVM **2**, HGB **2**, logistic **2**, and the **2** existing QDA+logistic ensembles.
After round-2 screening, allow at most **2 finalists per main family**; **1 each** for MDA/CatBoost/ET only if competitive alone or useful in a vote.
LDA/linear SVM: **0 standalone confirmations**, at most **1 ensemble each** if their complementarity probe helps. RF/GNB/kNN: **0**.
Report paired error differences, both directions, errors per physical sign and per split, plus sensitivity to omitting each Speed20 sign.
The 25 folds broaden sign coverage but reuse photos/signs across splits; they are correlated confirmation, not 25 independent experiments. Freeze before locked-test evaluation.

**What I did:** checked the allowed implementation, job settings and saved minima/votes; proposed bounded grids, feature probes and earlier confirmation. No files changed.