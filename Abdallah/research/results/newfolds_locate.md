# Sign-locating fix on the new folds

Gate fires on 0 normal photos and 1153 corner copies (of 5550). The fix acts only when the answer is Speed 20 or 30.

| Shuffle | Form | Accuracy | Weighted F1 | Macro F1 | Mistakes | Speed 20 recall |
|---|---|---:|---:|---:|---:|---:|
| 0 | normal, plain | 99.53% | 0.9953 | 0.9850 | 26 | 90.7% |
| 0 | normal, fix A (plain answer 20/30) | 99.53% | 0.9953 | 0.9850 | 26 | 90.7% |
| 0 | normal, fix B (re-centred answer 20/30) | 99.53% | 0.9953 | 0.9850 | 26 | 90.7% |
| 0 | normal, fix C (always) | 99.53% | 0.9953 | 0.9850 | 26 | 90.7% |
| 0 | corner, plain | 30.45% | 0.2877 | 0.2323 | 3860 | 0.0% |
| 0 | corner, true position | 98.31% | 0.9827 | 0.9616 | 94 | 76.7% |
| 0 | corner, fix A | 30.92% | 0.2924 | 0.2533 | 3834 | 5.3% |
| 0 | corner, fix B | 43.89% | 0.4341 | 0.4160 | 3114 | 32.0% |
| 0 | corner, fix C | 45.01% | 0.4438 | 0.4230 | 3052 | 32.0% |
| 0 | normal photos newly broken / fixed, fix | | | | 0 / 0 | |
| 0 | normal photos newly broken / fixed, fixB | | | | 0 / 0 | |
| 0 | normal photos newly broken / fixed, fixC | | | | 0 / 0 | |
| 1 | normal, plain | 99.48% | 0.9947 | 0.9847 | 29 | 91.3% |
| 1 | normal, fix A (plain answer 20/30) | 99.48% | 0.9947 | 0.9847 | 29 | 91.3% |
| 1 | normal, fix B (re-centred answer 20/30) | 99.48% | 0.9947 | 0.9847 | 29 | 91.3% |
| 1 | normal, fix C (always) | 99.48% | 0.9947 | 0.9847 | 29 | 91.3% |
| 1 | corner, plain | 30.45% | 0.2885 | 0.2320 | 3860 | 0.0% |
| 1 | corner, true position | 98.36% | 0.9831 | 0.9593 | 91 | 74.0% |
| 1 | corner, fix A | 30.90% | 0.2927 | 0.2506 | 3835 | 4.7% |
| 1 | corner, fix B | 43.80% | 0.4336 | 0.4173 | 3119 | 33.3% |
| 1 | corner, fix C | 44.92% | 0.4433 | 0.4244 | 3057 | 33.3% |
| 1 | normal photos newly broken / fixed, fix | | | | 0 / 0 | |
| 1 | normal photos newly broken / fixed, fixB | | | | 0 / 0 | |
| 1 | normal photos newly broken / fixed, fixC | | | | 0 / 0 | |
| 2 | normal, plain | 99.48% | 0.9947 | 0.9847 | 29 | 91.3% |
| 2 | normal, fix A (plain answer 20/30) | 99.48% | 0.9947 | 0.9847 | 29 | 91.3% |
| 2 | normal, fix B (re-centred answer 20/30) | 99.48% | 0.9947 | 0.9847 | 29 | 91.3% |
| 2 | normal, fix C (always) | 99.48% | 0.9947 | 0.9847 | 29 | 91.3% |
| 2 | corner, plain | 30.13% | 0.2849 | 0.2302 | 3878 | 0.0% |
| 2 | corner, true position | 98.38% | 0.9834 | 0.9628 | 90 | 77.3% |
| 2 | corner, fix A | 30.61% | 0.2896 | 0.2516 | 3851 | 5.3% |
| 2 | corner, fix B | 43.44% | 0.4311 | 0.4165 | 3139 | 33.3% |
| 2 | corner, fix C | 44.65% | 0.4416 | 0.4241 | 3072 | 33.3% |
| 2 | normal photos newly broken / fixed, fix | | | | 0 / 0 | |
| 2 | normal photos newly broken / fixed, fixB | | | | 0 / 0 | |
| 2 | normal photos newly broken / fixed, fixC | | | | 0 / 0 | |
