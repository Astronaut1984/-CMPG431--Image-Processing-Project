# Baseline: today's pipeline on the new folds

3 frozen shuffles x 5 folds over the 185 signs outside the locked test (5,550 photos). The locked test was not used. Code: `research/baseline_newfolds.py`.

| Shuffle | Accuracy | Weighted F1 | Mistakes | Fold accuracies | Spread | Speed 20 recall |
|---|---:|---:|---:|---|---:|---:|
| 0 | 99.33% | 0.9933 | 37 | 99.2% / 99.2% / 99.2% / 99.4% / 99.7% | 0.20% | 88.7% |
| 1 | 99.41% | 0.9940 | 33 | 99.5% / 98.9% / 99.5% / 99.5% / 99.6% | 0.28% | 89.3% |
| 2 | 99.39% | 0.9938 | 34 | 99.8% / 99.6% / 99.5% / 99.2% / 98.8% | 0.37% | 89.3% |

**Recall per class** (share of each sign recognised)

| Shuffle | Speed 20 | Speed 30 | No trucks | Priority | Straight |
|---|---:|---:|---:|---:|---:|
| 0 | 88.7% | 99.2% | 99.8% | 99.7% | 100.0% |
| 1 | 89.3% | 99.3% | 99.8% | 99.9% | 100.0% |
| 2 | 89.3% | 99.3% | 99.8% | 99.7% | 100.0% |

**Accuracy by damage label** (labels: research/results/defect_labels_check.md)

| Label | Photos | shuffle 0 | shuffle 1 | shuffle 2 |
|---|---:|---:|---:|---:|
| covered | 1817 | 99.01% | 99.17% | 99.12% |
| glare | 1218 | 99.10% | 99.26% | 99.10% |
| streaks | 800 | 99.62% | 99.38% | 99.38% |
| dark | 1032 | 99.81% | 99.71% | 99.81% |
| washed | 283 | 97.53% | 97.88% | 97.53% |
| blurry | 200 | 99.50% | 99.50% | 99.50% |
| small | 1052 | 97.72% | 97.91% | 98.10% |
| clean | 1295 | 99.77% | 99.77% | 99.77% |
