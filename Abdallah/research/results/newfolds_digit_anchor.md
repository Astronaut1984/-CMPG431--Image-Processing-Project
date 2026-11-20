# Referee with a zero-aligned digit opinion

3 frozen shuffle(s), 5 folds each, 185 signs and 5,550 photos. Evaluation via `research/baseline_newfolds.py`.

| Shuffle | Accuracy | Weighted F1 | Mistakes | Fold accuracies | Spread | Speed 20 recall |
|---|---:|---:|---:|---|---:|---:|
| 0 | 99.66% | 0.9966 | 19 | 99.5% / 99.7% / 99.7% / 99.6% / 99.7% | 0.10% | 94.0% |
| 1 | 99.59% | 0.9958 | 23 | 99.6% / 99.2% / 99.6% / 99.5% / 99.9% | 0.22% | 93.3% |
| 2 | 99.60% | 0.9960 | 22 | 100.0% / 99.7% / 99.5% / 99.6% / 99.0% | 0.31% | 94.0% |

**Recall per class** (share of each sign recognised)

| Shuffle | Speed 20 | Speed 30 | No trucks | Priority | Straight |
|---|---:|---:|---:|---:|---:|
| 0 | 94.0% | 99.6% | 99.9% | 99.9% | 100.0% |
| 1 | 93.3% | 99.5% | 99.8% | 99.9% | 100.0% |
| 2 | 94.0% | 99.5% | 99.8% | 99.8% | 100.0% |

**Accuracy by damage label** (labels: research/results/defect_labels_check.md)

| Label | Photos | shuffle 0 | shuffle 1 | shuffle 2 |
|---|---:|---:|---:|---:|
| covered | 1817 | 99.39% | 99.23% | 99.28% |
| glare | 1218 | 99.51% | 99.43% | 99.34% |
| streaks | 800 | 99.75% | 99.62% | 99.62% |
| dark | 1032 | 99.71% | 99.61% | 99.71% |
| washed | 283 | 98.59% | 98.23% | 98.23% |
| blurry | 200 | 100.00% | 100.00% | 100.00% |
| small | 1052 | 98.67% | 98.48% | 98.57% |
| clean | 1295 | 99.92% | 99.92% | 99.92% |
