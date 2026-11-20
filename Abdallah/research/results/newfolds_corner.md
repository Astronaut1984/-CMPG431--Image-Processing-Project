# Baseline: today's pipeline on the new folds

3 frozen shuffles x 5 folds over the 185 signs outside the locked test (5,550 photos). The locked test was not used. Code: `research/baseline_newfolds.py`.

| Shuffle | Accuracy | Weighted F1 | Mistakes | Fold accuracies | Spread | Speed 20 recall |
|---|---:|---:|---:|---|---:|---:|
| 0 | 99.50% | 0.9949 | 28 | 99.4% / 99.3% / 99.6% / 99.5% / 99.6% | 0.13% | 91.3% |
| 1 | 99.53% | 0.9953 | 26 | 99.7% / 99.0% / 99.6% / 99.6% / 99.6% | 0.25% | 93.3% |
| 2 | 99.46% | 0.9946 | 30 | 99.9% / 99.6% / 99.5% / 99.4% / 98.8% | 0.39% | 92.0% |

**Recall per class** (share of each sign recognised)

| Shuffle | Speed 20 | Speed 30 | No trucks | Priority | Straight |
|---|---:|---:|---:|---:|---:|
| 0 | 91.3% | 99.3% | 99.9% | 99.9% | 100.0% |
| 1 | 93.3% | 99.3% | 99.9% | 99.8% | 100.0% |
| 2 | 92.0% | 99.3% | 99.9% | 99.7% | 100.0% |

**Accuracy by damage label** (labels: research/results/defect_labels_check.md)

| Label | Photos | shuffle 0 | shuffle 1 | shuffle 2 |
|---|---:|---:|---:|---:|
| covered | 1817 | 99.01% | 99.23% | 99.06% |
| glare | 1218 | 99.34% | 99.26% | 99.18% |
| streaks | 800 | 99.62% | 99.62% | 99.38% |
| dark | 1032 | 99.71% | 99.81% | 99.71% |
| washed | 283 | 98.59% | 98.23% | 97.88% |
| blurry | 200 | 99.50% | 100.00% | 100.00% |
| small | 1052 | 98.19% | 98.48% | 98.29% |
| clean | 1295 | 99.92% | 99.85% | 99.85% |
