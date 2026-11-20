# Baseline: today's pipeline on the new folds

3 frozen shuffles x 5 folds over the 185 signs outside the locked test (5,550 photos). The locked test was not used. Code: `research/baseline_newfolds.py`.

| Shuffle | Accuracy | Weighted F1 | Mistakes | Fold accuracies | Spread | Speed 20 recall |
|---|---:|---:|---:|---|---:|---:|
| 0 | 99.30% | 0.9929 | 39 | 99.1% / 99.3% / 99.3% / 99.3% / 99.5% | 0.13% | 87.3% |
| 1 | 99.33% | 0.9933 | 37 | 99.5% / 98.7% / 99.5% / 99.5% / 99.6% | 0.33% | 88.7% |
| 2 | 99.23% | 0.9922 | 43 | 99.6% / 99.3% / 99.5% / 99.1% / 98.5% | 0.42% | 86.7% |

**Recall per class** (share of each sign recognised)

| Shuffle | Speed 20 | Speed 30 | No trucks | Priority | Straight |
|---|---:|---:|---:|---:|---:|
| 0 | 87.3% | 99.2% | 99.9% | 99.7% | 100.0% |
| 1 | 88.7% | 99.2% | 99.8% | 99.7% | 100.0% |
| 2 | 86.7% | 99.0% | 99.8% | 99.7% | 100.0% |

**Accuracy by damage label** (labels: research/results/defect_labels_check.md)

| Label | Photos | shuffle 0 | shuffle 1 | shuffle 2 |
|---|---:|---:|---:|---:|
| covered | 1817 | 99.06% | 99.12% | 98.84% |
| glare | 1218 | 99.10% | 98.93% | 99.01% |
| streaks | 800 | 99.38% | 99.38% | 99.12% |
| dark | 1032 | 99.71% | 99.71% | 99.61% |
| washed | 283 | 97.17% | 97.17% | 97.53% |
| blurry | 200 | 99.50% | 99.50% | 99.50% |
| small | 1052 | 97.72% | 97.72% | 97.53% |
| clean | 1295 | 99.77% | 99.77% | 99.77% |
