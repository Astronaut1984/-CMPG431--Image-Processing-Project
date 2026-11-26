**Keep the shipped SVM as reference; the four-member mean is the provisional leader: 87 errors (37 outside pair), versus 96 (50).** The nine-error gain still needs paired, sign-level inspection.

1. **Round 2: all 25 folds, at most eight settings per family.**
   Use HOG throughout. `P=std→PCA`; `SP=P→std`; `Z=std` without PCA. Cartesian products below are explicit; retain cached references separately.
   - **SVM — reasonably fair; PCA dimension remains unexplored. Eight:** policy A, no class weights; `(P128/P192/P384) × C{1,10}`, `gmult=1` (six); add `(P192,C0.3,g0.3)` and `(P384,C1,g0.3)`.
   - **LDA — insufficient dimensional coverage. Eight:** policy B, equal priors; `(P384/P768/Z) × shrinkage{auto,0.3}` (six); add `P384` with shrinkage `{0.1,0.6}`. Keep `solver=lsqr`; it supports shrinkage without needing an embedding. [Official documentation](https://scikit-learn.org/stable/modules/generated/sklearn.discriminant_analysis.LinearDiscriminantAnalysis.html)
   - **kNN-on-LDA — promising representation, under-tuned. Eight:** policy O, distance weights; `(P192/P384)→LDA × k{7,15,31}` (six); add `P768→LDA,k15`; add `P192→LDA,k15` under B. Keep the current automatic-shrinkage embedding.
   - **MLP — only one PCA size tested. Eight:** A, `h64`, `SP{64,128,256} × alpha{0.01,0.1}` (six); add `SP128,h128,alpha0.1`; add `SP128,h64,alpha0.1` under B.
   - **Logistic — SP384 cannot settle full-feature performance. Eight:** A, no class weights; `SP384,C{0.0003,0.003,0.03}`; `SP768,C{0.001,0.01}`; `Z,C{0.001,0.01,0.1}`.
   - Check convergence warnings before interpreting MLP/logistic losses; increase iteration limits only where necessary.
   - Apply the two-finalist rule across old and new settings, retain shipped SVM, and refit each finalist’s inner-trained combiner at **C=1**.

2. **Pre-register these six vote pipelines.**
   Freeze the current SVM, kNN, LDA and MLP members for this comparison; do not silently substitute round-2 winners.
   - SVM+kNN+LDA+MLP **mean** — primary.
   - SVM+LDA **mean** — smaller alternative.
   - SVM+kNN+LDA **mean** — MLP ablation.
   - SVM+kNN+LDA+MLP **stack**, routing stack `C=0.1` — matched control.
   - Four-member mean, `j1_input=False`.
   - SVM+LDA mean, `j1_input=False`.
   Keep the final combiner **stack/C=1** throughout; only the last two omit judge-1 opinions. “Mean” remains your calibrated probability mean.
   Keep MLP: its standalone weakness does not negate the observed improvement from adding it to the mean.
   For the matched four-member comparison, mean versus stack changes routing while retaining identical final-combiner inputs: **87 versus 92**, outside pair **37 versus 42**.

3. **Trim the heavy list.**
   - Keep the **three HOG/Z logistic settings above on 25 folds**, counted within its eight-setting budget.
   - Five-fold screen only: HOG/Z linear SVM, A, no class weights, `C{0.001,0.01}`.
   - Also screen HOG block-L1→additive-chi² linear SVM, O, no class weights: `(steps,C)={(1,0.01),(1,0.1),(2,0.1)}`.
   - Drop U variants, balanced-weight expansion and the remaining heavy settings this round. Promote at most two linear-SVM settings by the existing rule.
   The nonlinear map deserves a small screen despite weak SP384 logistic; it changes the representation. [Official documentation](https://scikit-learn.org/stable/modules/kernel_approximation.html)

4. **Fairness and implementation qualifications.**
   - A/B/O, augmentation and priors are legitimate **system choices**, but their differences prevent attributing results solely to classifier family. The B-policy probes above provide limited matched checks.
   - `priors=orig` correctly uses original-photo frequencies; balanced class weights under A instead reflect augmented-row frequencies. These interventions are not equivalent.
   - Votes supply more judge-1 pair columns than single models. Valid for selecting complete systems; use the two `j1_input=False` controls to compare routing with identical combiner inputs.
   - **DEV5 selector mismatch:** `free_select.screened()` still excludes RF/ET T/Tp. Include them before promotion, or those screened results will be skipped.
   - **DEV5 is justified; DEV6 is reasonable pruning**, without establishing that QDA/GNB could never contribute to an ensemble.
   - CV skips judge-2 scoring for wrongly routed non-pair photos. Error totals remain valid; final confusion matrices and macro-F1 can differ. Score those photos before using macro-F1 as a tie-breaker.
   - Shared preparation is appropriate when confined to the same training partition and steps. Repeated development selection remains optimistic: report paired fixes/regressions, five split totals and physical-sign sensitivity; freeze before untouched-sign testing.

**What I did:** checked section 3 and the code; specified bounded grids, six votes, a trimmed heavy list and concrete comparison issues. No files changed.