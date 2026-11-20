# Baseline: today's pipeline on the new folds

3 frozen shuffles x 5 folds over the 185 signs outside the locked test (5,550 photos). The locked test was not used. Code: `research/baseline_newfolds.py`.

| Shuffle | Accuracy | Weighted F1 | Mistakes | Fold accuracies | Spread | Speed 20 recall |
|---|---:|---:|---:|---|---:|---:|
| 0 | 99.53% | 0.9953 | 26 | 99.5% / 99.6% / 99.5% / 99.5% / 99.7% | 0.10% | 90.7% |
| 1 | 99.48% | 0.9947 | 29 | 99.5% / 98.9% / 99.5% / 99.6% / 99.8% | 0.29% | 91.3% |
| 2 | 99.48% | 0.9947 | 29 | 99.9% / 99.7% / 99.5% / 99.5% / 98.7% | 0.43% | 91.3% |

**Recall per class** (share of each sign recognised)

| Shuffle | Speed 20 | Speed 30 | No trucks | Priority | Straight |
|---|---:|---:|---:|---:|---:|
| 0 | 90.7% | 99.5% | 99.9% | 99.9% | 100.0% |
| 1 | 91.3% | 99.3% | 99.8% | 99.9% | 100.0% |
| 2 | 91.3% | 99.4% | 99.8% | 99.8% | 100.0% |

**Accuracy by damage label** (labels: research/results/defect_labels_check.md)

| Label | Photos | shuffle 0 | shuffle 1 | shuffle 2 |
|---|---:|---:|---:|---:|
| covered | 1817 | 99.34% | 99.23% | 99.23% |
| glare | 1218 | 99.34% | 99.34% | 99.34% |
| streaks | 800 | 99.62% | 99.38% | 99.25% |
| dark | 1032 | 99.81% | 99.61% | 99.71% |
| washed | 283 | 97.88% | 97.88% | 98.23% |
| blurry | 200 | 99.50% | 100.00% | 100.00% |
| small | 1052 | 98.29% | 98.29% | 98.29% |
| clean | 1295 | 99.85% | 99.77% | 99.77% |
