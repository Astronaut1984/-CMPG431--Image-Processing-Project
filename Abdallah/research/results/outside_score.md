# Outside test score: model trained on all 6,960 photos

Outside test = the 2,250 GTSRB test photos of our 5 classes (signs we never had). Reported once; it never chooses.

| Set | Accuracy | Weighted F1 | Mistakes | Speed 20 | Speed 30 | No trucks | Priority | Straight |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| clean | 99.87% | 0.9987 | 3 | 100.0% | 100.0% | 99.7% | 99.8% | 100.0% |
| damaged | 99.16% | 0.9913 | 19 | 80.0% | 99.6% | 99.7% | 99.5% | 100.0% |

**Damaged set by strength**

| Group | Photos | Accuracy |
|---|---:|---:|
| high | 1125 | 98.93% |
| medium | 1125 | 99.38% |

**Damaged set by combination**

| Group | Photos | Accuracy |
|---|---:|---:|
| global+rain | 751 | 99.07% |
| disc | 731 | 99.73% |
| polygon | 768 | 98.70% |
