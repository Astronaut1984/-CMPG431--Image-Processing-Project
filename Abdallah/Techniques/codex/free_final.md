FINAL REVIEW of the free model search report (read-only). Read Techniques/results/free_report.html (the PDF source), Techniques/free/FROZEN.json,
Techniques/free/report_text.json, and the result files it is built from (Techniques/results/stack/*.json, specs with "folds": "tests" and "all").
Your earlier answers: Techniques/codex/free_*_answer.md.

The one-time test after freezing F2 (your pre-registered rule) showed: F2 best on the 5 split tests (5.0 vs 6.2 mistakes per test for F) but worse on the
independent outside test (damaged 98.95% vs 99.22%, clean 99.75% vs 99.83%); the "new judge 2 only" pipeline (today's judge 1 + svm LA P96 + qda LA+ink
+ mlpD + templates) equals F on the outside test and is slightly better on split tests (6.0) and folds (96 vs 107). The report recommends NOT adopting F2
and marks "new judge 2 only" green.

YOUR TASK (<= 30 lines): 1) Check every number in the "In one look" box and the headline table against the result files; list any mismatch.
2) Is the recommendation honest given the pre-registration (F2 was frozen; the green row is a control chosen after seeing the tests)? Suggest exact
wording if it overclaims. 3) Any claim in the caveats or Codex box that is wrong or missing. Do not change files.
