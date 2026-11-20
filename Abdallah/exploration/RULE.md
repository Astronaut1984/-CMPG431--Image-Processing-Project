# Selection rule (written 2026-11-20 18:15 local time, before the remaining combinations were scored)

Known at this time: on all 43 splits, today's pipeline (in-run) = 36.37 mean fold mistakes per split; adding the
zero-aligned digit reader to the 20/30 referee = 24.74 (better on 43/43). Codex's ring alignment (stage 1) is being
re-run with today's PCA 192; the other referee readers and the 30-vs-trucks referee are being scored on all 43 splits.

1. Only fold scores (each split's 5 folds, all 43 splits) choose. No test or outside score is computed before CHOICE.md.
2. Main measure: mean fold mistakes per split over the 43 splits. Also shown: per family, the 33 splits not used for
   screening, splits better/worse than the baseline, weighted F1, clean vs damaged photos.
3. The winner is the candidate with the fewest mean mistakes, EXCEPT that a simpler candidate (fewer parts) is preferred
   when it is within 0.5 mistakes per split of the best (about 1 photo in 12,000; below that the ranking is noise).
4. A candidate must be better than the baseline on at least 35 of the 43 splits to be a finalist.
5. Test-time grouping is judged separately (it needs several photos of the same sign in the test). It is reported as an
   add-on on top of the winner, never chosen as the winner itself.
6. At most 5 finalists go to the tests + outside test: the baseline is scored too, as the reference.
