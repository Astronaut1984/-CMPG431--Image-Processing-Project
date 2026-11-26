# FINALISTS (written 2026-11-23 04:53 local time, from fold scores only)

No candidate has been scored on any split test or on the outside test before this file.

| Candidate | Added parts | Mistakes per split (5 splits) | Mean | Macro F1 | Weighted F1 | Better than shipped on |
|---|---:|---|---:|---:|---:|---:|
| E_ring_anchor_tmpl | 4 | 23 / 18 / 21 / 25 / 18 | 21.0 | 0.9902 | 0.9962 | 5 of 5 |
| C_eqclahe_anchor_tmpl | 4 | 25 / 20 / 23 / 23 / 18 | 21.8 | 0.9896 | 0.9961 | 5 of 5 |
| F_anchor_tmpl | 3 | 26 / 19 / 21 / 24 / 20 | 22.0 | 0.9895 | 0.9961 | 5 of 5 |
| G_tunedsvm_anchor_tmpl | 4 | 28 / 19 / 22 / 25 / 23 | 23.4 | 0.9898 | 0.9958 | 5 of 5 |
| A_anchor | 2 | 27 / 19 / 22 / 28 / 22 | 23.6 | 0.9884 | 0.9958 | 5 of 5 |
| H_anchor_nocombiner | 1 | 27 / 23 / 25 / 23 / 21 | 23.8 | 0.9881 | 0.9957 | 5 of 5 |
| B_eqclahe_anchor | 3 | 27 / 22 / 26 / 26 / 23 | 24.8 | 0.9874 | 0.9956 | 5 of 5 |
| D_eqclahe_only | 1 | 33 / 29 / 35 / 34 / 33 | 32.8 | 0.9816 | 0.9941 | 4 of 5 |
| shipped | 0 | 36 / 30 / 35 / 38 / 36 | 35.0 | 0.9800 | 0.9937 | 0 of 5 |

Best mean: E_ring_anchor_tmpl (21.0). Within 1.0 of it: E_ring_anchor_tmpl, C_eqclahe_anchor_tmpl, F_anchor_tmpl.
**Winner (frozen now, before any test score): F_anchor_tmpl** (22.0 vs 35.0 mistakes per split, 3 added parts).
Finalists scored once on the 5 split tests and the outside test: F_anchor_tmpl, E_ring_anchor_tmpl, C_eqclahe_anchor_tmpl; reference: shipped.
The split tests are NOT fully independent: every test sign of each split is in the folds of the other 4 chosen splits (checked: 223 of 223). Only the outside test is untouched by this search.
