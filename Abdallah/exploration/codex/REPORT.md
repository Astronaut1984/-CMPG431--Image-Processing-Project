# Classical traffic-sign redesigns

## S4 grouped validation

Split order is `new01_s0`, `new02_s0`, `locked_s0`, `ali_01`. Counts are validation mistakes. **Outside 20/30** includes mistakes the digit referee cannot repair. **Approx. full** combines the stage-1 score with the cached digit opinion. W–L counts exact split wins and losses against `base`. [Harness table](../results/codex_s1_screen.md) · [Per-split counts](../results/codex_s1_screen.json)

| Design | Mistakes per split | Total | Outside 20/30 | Approx. full | Raw W–L | Approx. W–L |
|---|---|---:|---:|---:|---:|---:|
| Base · grayscale/red HOG + LBP | 51 / 55 / 38 / 68 | 212 | 41 | 142 | — | — |
| PHOG · signed gradient pyramids | 109 / 104 / 75 / 118 | 406 | 145 | 257 | 0–4 | 0–4 |
| Color HOG · max-channel HOG + red HOG + LBP | 52 / 54 / 43 / 67 | 216 | 51 | 151 | 2–2 | 1–3 |
| Family · coarse color router and red-sign SVM | 206 / 213 / 190 / 266 | 875 | 697 | 795 | 0–4 | 0–4 |
| Resolution · size-gated blend of global and small-image SVMs | 52 / 55 / 38 / 68 | 213 | 41 | 142 | 0–1 | 0–0 |
| CoHOG · local gradient co-occurrences and red HOG | 60 / 66 / 54 / 90 | 270 | 59 | 156 | 0–4 | 1–3 |
| Radial · signed gradient histograms in polar sectors | 69 / 74 / 55 / 89 | 287 | 82 | 176 | 0–4 | 0–4 |
| Local DCT · overlapping luminance and redness tiles | 111 / 105 / 94 / 115 | 425 | 202 | 296 | 0–4 | 0–4 |
| VLAD · spatial RootSIFT residuals and color layout | 396 / 436 / 348 / 431 | 1,611 | 905 | 1,013 | 0–4 | 0–4 |
| Chi-square · Nyström kernel and linear SVM on PHOG | 119 / 97 / 94 / 133 | 443 | 108 | 219 | 0–4 | 0–4 |
| Whitening · regularized within-class whitening on color HOG | 46 / 45 / 36 / 52 | 179 | 51 | 137 | 4–0 | 3–1 |
| Prototypes · nearest track centroids per class | 114 / 114 / 102 / 139 | 469 | 112 | 219 | 0–4 | 0–4 |
| Patches · trimmed vote across overlapping patch SVMs | 51 / 49 / 32 / 55 | 187 | 54 | 137 | 3–0 | 2–2 |
| Morphology · pooled directional black-hat and top-hat filters | 170 / 187 / 137 / 216 | 710 | 290 | 396 | 0–4 | 0–4 |
| Ring · guarded red-ring affine alignment + base descriptor | 47 / 45 / 35 / 63 | 190 | 46 | 127 | 4–0 | 4–0 |

## Follow-up on the remaining P10 splits

Split order is `new03_s0`, `new04_s0`, `new05_s0`, `ali_02`, `ali_03`, `ali_04`. [Harness table](../results/codex_s1_extra.md) · [Per-split counts](../results/codex_s1_extra.json)

| Design | Mistakes per split | Total | Outside 20/30 | Approx. full | Raw W–L | Approx. W–L |
|---|---|---:|---:|---:|---:|---:|
| Base | 76 / 67 / 61 / 71 / 72 / 77 | 424 | 71 | 255 | — | — |
| Ring | 66 / 59 / 53 / 54 / 63 / 63 | 358 | 73 | 238 | 6–0 | 5–0 |
| Whitening | 65 / 59 / 55 / 53 / 62 / 62 | 356 | 77 | 251 | 6–0 | 2–2 |
| Patches | 62 / 57 / 58 / 61 / 62 / 56 | 356 | 86 | 249 | 6–0 | 3–2 |

## Recommendation

- **Confirm guarded ring alignment on all 43 splits.** Across P10 it improved raw mistakes from 636 to 548 and approximate full mistakes from 397 to 365. It won nine approximate comparisons and tied one. Outside-pair mistakes rose from 112 to 119, so the full confirmation should track both routing errors and weighted F1.
- Whitening and Patches reached 388 and 386 approximate mistakes on P10. Both added outside-pair errors. Whitening offers a smaller model, and Patches had the highest latency among the finalists.

## Stage-1 inference cost

Median single-photo feature extraction, label prediction and pair scoring over 80 validation photos. Size is the uncompressed serialized fold model in decimal MB. Base was profiled on `new03_s0` and the redesigns on `new01_s0`. Run-to-run timing can vary with machine load.

| Design | ms/photo | Model MB |
|---|---:|---:|
| [Base](../results/codex_profile_base.json) | 1.72 | 6.52 |
| [Ring](../results/codex_profile_codex_ring.json) | 2.92 | 6.48 |
| [Whitening](../results/codex_profile_codex_whiten.json) | 2.63 | 4.13 |
| [Patches](../results/codex_profile_codex_patches.json) | 6.59 | 5.85 |
| [Color HOG](../results/codex_profile_codex_colorhog.json) | 1.32 | 4.00 |
| [Resolution](../results/codex_profile_codex_resolution.json) | 3.08 | 9.49 |

## Separate Speed 20/30 opinion

The pair harness scores true Speed 20/30 examples with a binary stage-1 proxy. P10 split order is `new01_s0`, `new02_s0`, `new03_s0`, `new04_s0`, `new05_s0`, `locked_s0`, `ali_01`, `ali_02`, `ali_03`, `ali_04`. [Harness table](../results/codex_pair_screen.md) · [Per-split counts](../results/codex_pair_screen.json)

| Opinions | Mistakes per split | Total | 20 → 30 | 30 → 20 | W–L |
|---|---|---:|---:|---:|---:|
| Stage-1 proxy + digit | 26 / 21 / 33 / 25 / 34 / 23 / 33 / 32 / 27 / 34 | 288 | 197 | 91 | — |
| Add binary whitening opinion | 26 / 21 / 35 / 25 / 36 / 21 / 36 / 33 / 29 / 37 | 299 | 199 | 100 | 1–6 |

- Adding the binary whitening score increased errors, especially Speed 30 → Speed 20. Its color HOG features share information with the stage-1 proxy, which may limit what the extra opinion contributes.

## What failed

- The family router added the most outside-pair errors among the HOG designs. Its coarse color layout likely struggles when damage masks the family cues, and a wrong route is final.
- PHOG, polar histograms, local DCT, spatial VLAD, CoHOG, and morphology plausibly lost some of the fine stroke placement preserved by the baseline descriptor. The chi-square map reduced PHOG's outside-pair errors, while its raw mistakes increased. Track prototypes likely provided too little coverage of variation across signs.
- Color HOG reduced inference cost and added outside-pair errors. The size-gated blend matched the approximate baseline score at higher cost. Photo dimensions alone cannot identify blur or synthetic downsampling that preserves the original dimensions.

## Harness and limits

- The stage-1 screen used the light training recipe. All scores here come from grouped validation folds. The repeated splits reuse the same pool of tracks.
- The approximate referee uses other folds' predictions from first-level models that may have trained on the referee's held-out fold. Full confirmation with multi-crop training, nested grouped folds for the referee, and weighted F1 remains pending.
- The harness substitutes `-1` for missing approximate scores when totaling its Markdown table. Both stage-1 comparisons use complete digit caches. Its nonempty crop configurations also share the `_mc` cache suffix, so changing the crop list can reuse stale results.
- The `--jobs` flag caps fold fits. Feature extraction has its own worker default, so [the launcher](run_screen.py) capped extraction separately and checked free commit before feature extraction. Memory dips caused retries and pauses during screening.
