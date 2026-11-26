ROUND 3 critique, JUDGE 2 (Speed 20 vs 30), and the full two-judge pipeline. Your previous answers: codex/free_r1_pair_answer.md,
codex/free_r2_pair_answer.md. Code: Techniques/free.py, stack.py, free_jobs.py, fsets.py.

What changed after your round-2 review (verify in code):
- Judge 1's pair input is now its OVO (0,1) SVM margin (free.scores_of kind "margin+pair"; stack.pair_diff), as pipeline/classifier.pair_score.
- Scores are stored as natural-log probabilities (no 4-decimal rounding).
- FINDING: at full precision QDA/MLP give log-odds of +-100s; uncapped, they dominate every vote: svmLA+qdaLA+mlp mean went 50 -> 67.
  The old rounded probabilities had capped confidence at 99.99% (log-odds +-9.21) by accident. I now cap deliberately
  (stack.CAP = 9.21, applied to member log-odds / log-probabilities before calibration); the votes reproduce 50 / 55 exactly.
  This cap was chosen AFTER seeing both results (it is the round-1/2 behaviour, not a tuned value). Say if you see a better principled transform.

Round 3 (your 24 pre-registered settings, all 25 folds, 9,750 scorings of true 20/30 photos, 26 Speed-20 sign-folds), best per family:
SVM lefthog+anchor P96 C1 g1 57 | P64 g0.5 59 | P64 65 | LA+ink P64 64 | LA+struct 67 | anchor 76 | P32 74 | C3 70
QDA LA+ink P32 reg0.5 60 | LA+struct 66 | LA reg 0.3/0.5/0.7: 69/68/68 | P48 70 | P16 97 | anchor 89
MLP: D SP32 h32 a3 74 (reference) | LA h32 a1 77 | LA h32 a3 84 | LA+struct 86 | LA+ink 88 | a10 119 | anchor 127
Vote of the round-3 best three (svm LA P96 + qda LA+ink + mlpD): mean 52, stack 55; earlier svmLA+qdaLA+mlpD mean 50.

PIPELINES (pre-registered; judge 1 = shipped RBF SVM on hog 4,544, P192 C10 balanced; combiner = logistic C=1 on standardised inputs
[judge-1 OVO margin, specialists, templates], fitted on grouped 3-fold inner OOF scores; mistakes summed over 25 folds = 5 splits x all pool photos):
judge 1 alone 271 (outside the pair 50, 20->30 203, 30->20 18) | shipped-like (digit SVM) 174 [75/49] | F reference (svmF + templates) 107 [45/12]
| svmLA + templates 102 [40/12] | svmLA + qdaLA + mlpD + templates 99 [35/14] | round-3 best three + templates 96 [31/15]
| same two as calibrated MEAN of all inputs: 104 [51/3], 106 [52/4].   (Every pipeline has the same 50 mistakes outside the pair.)
Per split (F vs round-3 best): ali_08 24/23, locked_s2 22/20, new04 22/20, new06 24/21, new08 15/12. Macro F1 0.9902 vs 0.9919.
Photo level vs F: round-3 best fixes 21 of F's mistakes and adds 10. 20<->30 swaps by Speed-20 sign, F -> round-3:
0_00005 11->7, 0_00003 11->9, 0_00002 9->4, 0_00001 8->6, 1_00014 5->6, 0_00000 4->4.
Sanity: phase-1 full.py runs gave shipped 35.0 and F 22.0 mistakes per split; this framework gives 34.8 and 21.4.

YOUR TASK (<= 50 lines):
1. Is judge 2 at its best per family, or is one more bounded round justified? If so, exactly which settings (<= 8 total) and why.
2. Should the pipeline combiner change (C, inputs, adding the vote as one input, per-member caps), given mean < stack inside the pipeline
   but mean > stack standalone? Pre-register at most 4 pipeline variants.
3. Judge 1 now owns 50 of 96 mistakes. Its round-1 screen runs on the 5 tuning folds (Techniques/free_jobs.py r1_s1). An RBF SVM
   judge-1 fit takes ~9 s, so most families could be tuned on all 25 folds. Recommend a protocol for judge 1 (which families on 25 folds,
   which need the 5-fold screen first), and how to evaluate judge-1 candidates inside the pipeline (judge 2 fixed = round-3 best three).
4. Selection-bias statement I should put in the report about the 25-fold numbers, and what the final test should be.
