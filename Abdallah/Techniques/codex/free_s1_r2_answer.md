**Stop family tuning; spend the final round on six complete vote pipelines.** v1 remains the reference, not a proven improvement.

1. **Family search**
- Close SVM, kNN, LDA, MLP, trees/boosting, QDA, GNB and chi2 linear SVM for this project: **zero additional settings**.
- Cancel the remaining heavy Z-logistic run. Record it as **incomplete/resource-limited**, not evidence that full-feature logistic cannot compete.
- The repeated five-fold reversals argue against another screening round. Chi2’s potential contribution now needs an ensemble comparison.

2. **Freeze these members—all HOG; unspecified class weights are None.**
- **S:** shipped SVM, std>P192, A, C10, gmult1, balanced.
- **S′:** SVM, std>P128, A, C10, gmult1.
- **K:** kNN, std>P192>LDA, O, k15, distance.
- **K′:** kNN, std>P384>LDA, O, k7, distance.
- **L:** LDA, std>P384, B, shrinkage0.3, equal priors.
- **M:** MLP, std>P128>std, A, hidden[64], alpha0.1.
- **M′:** MLP, std>P64>std, A, hidden[64], alpha0.1.
- **H:** linear SVM, l1blocks:hog>chi2:2, O, C0.1.

| Final ID | Judge-1 members | Routing vote | j1_input |
|---|---|---|---|
| F1 = unchanged v1 | S+K+L+M | mean | True |
| F2 = existing v5 | S+K+L+M | mean | False |
| F3 | S+K+L+M+H | mean | True |
| F4 | S+K+L+M+H | mean | False |
| F5 | S′+K′+L+M′ | mean | True |
| F6 | S′+K′+L+M′+H | mean | True |

Use the existing **equal-weight calibrated probability mean**, retaining its C1 member calibrators.
Judge 2 stays frozen; refit its final **stack/C1 combiner** inside each outer training partition.
No additional routing stacks: the existing matched comparison favors mean. No substitutions after scoring.

3. **Pre-register selection**
- Compare F1–F6 **and the shipped single-SVM pipeline**, using complete-pipeline errors across all 25 folds.
- Keep candidates within **two errors of the minimum**; choose by: fewer judge-1 members, fewer final-combiner columns, fewer total errors, fewer outside-pair errors, then fixed ID order.
- This is a practical complexity preference, **not a statistical significance threshold**. On currently known results, it favors F2’s 88 over F1’s 87.
- Freeze the winner before testing. Evaluate it and the fixed v1/single-SVM reference controls once; never switch based on test results.

4. **Comparison qualifications**
- A/B/O, augmentation and priors differ: valid complete-system comparisons, but not isolated classifier-family comparisons.
- `j1_input=True` supplies **one pair column per member**. F1/F2 and F3/F4 separate routing gains from extra combiner information.
- Calibrators and combiners use grouped inner OOF scores; preserve that procedure. F5 changes several members together, so it tests a system, not individual contributions.
- Repeated split results are correlated; report split totals and paired changes grouped by physical sign. CV mistake totals remain valid despite skipped judge-2 scoring on wrongly routed non-pair photos.
- **Test limitation confirmed from split metadata:** every test sign in each selected split appears in another selected split’s development pool. These five tests are not globally untouched after joint selection; the outside test is independent only if its signs and results remained untouched.

**What I did:** reviewed the prior answer, four code files and split metadata; froze six candidates and a selection rule. No files changed.