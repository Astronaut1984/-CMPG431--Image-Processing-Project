# CHOICE (written 2026-11-20 19:36 local time, from fold scores only)

No candidate has been scored on any test or on the outside test before this file. (Some of the BASELINE's
own test scores were visible in the main session's run log while I checked its progress; they cannot
favour any candidate.)

Rule: RULE.md (written 18:15, before the last candidates were scored).

Baseline (in-run, today's pipeline): 36.37 mean fold mistakes per split.

| Candidate | Parts | Mean mistakes per split | Splits better than baseline (of 43) |
|---|---:|---:|---:|
| ring_mc:digit+anchor+templates|digit12 | 6 | 22.44 | 43 |
| ring_mc:digit+anchor+templates | 5 | 22.51 | 43 |
| ring_anc_mc:digit+anchor+templates | 6 | 23.28 | 43 |
| ring_mc:digit+anchor | 4 | 23.56 | 43 |
| base_mc:digit+anchor+templates | 4 | 23.65 | 43 |
| base_mc:digit+anchor+templates+blackhat+struct | 6 | 23.77 | 43 |
| base_mc:digit+anchor+templates+blackhat | 5 | 23.79 | 43 |
| base_mc:digit+anchor+templates|digit12 | 5 | 23.81 | 43 |
| ring_anc_mc:digit+anchor | 5 | 24.00 | 43 |
| base_mc:digit+anchor+blackhat | 4 | 24.58 | 43 |
| base_mc:digit+anchor+struct | 4 | 24.63 | 43 |
| base_mc:digit+anchor | 3 | 24.74 | 43 |
| base_mc:anchor | 2 | 24.86 | 43 |
| ring_anc_mc:digit | 4 | 26.28 | 43 |
| ring_mc:digit | 3 | 33.93 | 33 |
| base_mc:digit|digit12 | 3 | 36.49 | 13 |

Best: ring_mc:digit+anchor+templates|digit12 (22.44). Within 0.5 of it: ring_mc:digit+anchor+templates, ring_mc:digit+anchor+templates|digit12.
**Winner: ring_mc:digit+anchor+templates** (22.51 vs 36.37, better on 43 of 43 splits).

Finalists scored once on the 21 tests and the outside test (max 5), plus the baseline as reference:
1. ring_mc:digit+anchor+templates
2. base_mc:digit+anchor+templates
3. base_mc:digit+anchor
4. ring_mc:digit
- reference: base_mc:digit

Test-time grouping (grouping.local_vote, k=5, unsure < 0.8, agree > 0.7, frozen at 18:00 on ali_01/ali_02)
is applied as an ADD-ON to each finalist and reported separately; it is never the winner (RULE.md item 5).
