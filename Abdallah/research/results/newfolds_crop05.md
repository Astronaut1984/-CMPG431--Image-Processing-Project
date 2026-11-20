# Baseline: today's pipeline on the new folds

3 frozen shuffles x 5 folds over the 185 signs outside the locked test (5,550 photos). The locked test was not used. Code: `research/baseline_newfolds.py`.

| Shuffle | Accuracy | Weighted F1 | Mistakes | Fold accuracies | Spread | Speed 20 recall |
|---|---:|---:|---:|---|---:|---:|
| 0 | 99.17% | 0.9916 | 46 | 99.1% / 99.2% / 98.9% / 99.1% / 99.5% | 0.20% | 85.3% |
| 1 | 99.26% | 0.9925 | 41 | 99.3% / 98.6% / 99.4% / 99.3% / 99.8% | 0.39% | 86.7% |
| 2 | 99.24% | 0.9923 | 42 | 99.6% / 99.3% / 99.6% / 99.0% / 98.6% | 0.41% | 86.0% |

**Recall per class** (share of each sign recognised)

| Shuffle | Speed 20 | Speed 30 | No trucks | Priority | Straight |
|---|---:|---:|---:|---:|---:|
| 0 | 85.3% | 99.0% | 99.8% | 99.7% | 100.0% |
| 1 | 86.7% | 99.2% | 99.8% | 99.7% | 100.0% |
| 2 | 86.0% | 99.2% | 99.8% | 99.7% | 100.0% |

**Accuracy by damage label** (labels: research/results/defect_labels_check.md)

| Label | Photos | shuffle 0 | shuffle 1 | shuffle 2 |
|---|---:|---:|---:|---:|
| covered | 1817 | 98.95% | 99.23% | 99.06% |
| glare | 1218 | 98.85% | 98.93% | 99.18% |
| streaks | 800 | 99.25% | 99.12% | 99.12% |
| dark | 1032 | 99.71% | 99.71% | 99.61% |
| washed | 283 | 96.82% | 97.17% | 97.88% |
| blurry | 200 | 99.50% | 99.50% | 99.00% |
| small | 1052 | 97.43% | 97.62% | 97.81% |
| clean | 1295 | 99.77% | 99.77% | 99.77% |
