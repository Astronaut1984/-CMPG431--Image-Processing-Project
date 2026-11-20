**Recommend guarded red-ring affine alignment for full confirmation across all 43 splits.** Across ten grouped splits, it reduced raw mistakes from **636 to 548** and approximate two-stage mistakes from **397 to 365**, winning nine approximate comparisons and tying one. Outside-pair mistakes rose from 112 to 119. Its stage-1 model measured **6.48 MB** and **2.92 ms/photo**, versus 6.52 MB and 1.72 ms/photo for baseline. Full confirmation with a nested referee and weighted F1 remains pending. [Full report](<G:/Study/CMP31/Image Processing/Project/-CMPG431--Image-Processing-Project/Abdallah/exploration/codex/REPORT.md>)

S4 split order is `new01_s0`, `new02_s0`, `locked_s0`, `ali_01`. W–L counts exact split wins and losses against baseline.

| Design | Mistakes per split | Total | Outside 20/30 | Approx. full | Raw W–L | Approx. W–L |
|---|---|---:|---:|---:|---:|---:|
| Baseline HOG + LBP | 51 / 55 / 38 / 68 | 212 | 41 | 142 | — | — |
| Signed PHOG | 109 / 104 / 75 / 118 | 406 | 145 | 257 | 0–4 | 0–4 |
| Max-channel color HOG | 52 / 54 / 43 / 67 | 216 | 51 | 151 | 2–2 | 1–3 |
| Color-family routing | 206 / 213 / 190 / 266 | 875 | 697 | 795 | 0–4 | 0–4 |
| Resolution-gated SVM blend | 52 / 55 / 38 / 68 | 213 | 41 | 142 | 0–1 | 0–0 |
| Gradient co-occurrences | 60 / 66 / 54 / 90 | 270 | 59 | 156 | 0–4 | 1–3 |
| Polar gradient histograms | 69 / 74 / 55 / 89 | 287 | 82 | 176 | 0–4 | 0–4 |
| Local DCT | 111 / 105 / 94 / 115 | 425 | 202 | 296 | 0–4 | 0–4 |
| Spatial RootSIFT VLAD | 396 / 436 / 348 / 431 | 1,611 | 905 | 1,013 | 0–4 | 0–4 |
| Chi-square PHOG SVM | 119 / 97 / 94 / 133 | 443 | 108 | 219 | 0–4 | 0–4 |
| Within-class whitening | 46 / 45 / 36 / 52 | 179 | 51 | 137 | 4–0 | 3–1 |
| Nearest-track prototypes | 114 / 114 / 102 / 139 | 469 | 112 | 219 | 0–4 | 0–4 |
| Trimmed patch-SVM vote | 51 / 49 / 32 / 55 | 187 | 54 | 137 | 3–0 | 2–2 |
| Directional morphology | 170 / 187 / 137 / 216 | 710 | 290 | 396 | 0–4 | 0–4 |
| Guarded ring alignment | 47 / 45 / 35 / 63 | 190 | 46 | 127 | 4–0 | 4–0 |

The separate whitening opinion increased Speed 20/30 mistakes from **288 to 299** across P10.

I screened 14 classical redesigns, extended three to ten splits, tested one pair opinion, verified that every cached prediction belonged to a validation fold, and wrote `codex/REPORT.md`.