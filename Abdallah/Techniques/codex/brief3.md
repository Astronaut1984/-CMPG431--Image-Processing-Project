Read-only second opinion. Context: Techniques/ (feats.py, screen.py, full.py, configs.json, choose.py) runs a tuned technique search for a 5-class
traffic-sign classifier on 5 splits (ali_08, locked_s2, new04_s0, new06_s0, new08_s0) x grouped 5-fold CV. full.py reproduces the shipped
pipeline photo for photo (verified against comparison/results/abdallah_runs.json).
Screening summary (mean per split over 5 splits):
- Stage-1 (5-class, originals only), "outside pair" mistakes (not a 20<->30 swap) / all mistakes: shipped features default SVM 8.8/54.6;
  tuned SVM (PCA384,C3,gamma x0.5) 8.0/51.8; logistic best 10.8/42.2; LDA+kNN 9.6/42.2; RF raw 22/104; ExtraTrees 15/102; CatBoost 30/105; MLP 18/67; kNN >100.
  Feature variants (tuned SVM): equalise then CLAHE 8x8 7.6/47.4 (best); CLAHE 1,8x8 alone 8.0/47.4; Hu/Zernike/LTP/Gabor/colour hist/denoise/align/size/crop all 8.2-20.
- Specialist (20 vs 30 mistakes per split on true 20/30 photos): digit (shipped) 27.0 default, 20.8 tuned (PCA64,gamma x2); digit+anchor 15.6 default, 14.8 tuned (PCA192,C10,gamma x2);
  +struct/+lbpleft 14.8; +blackhat 16.2.
Full pipelines, fold mistakes per split [ali_08, locked_s2, new04, new06, new08] (mean):
  shipped 36/30/35/38/36 (35.0); A shipped s1 + digit+anchor specialist 27/19/22/28/22 (23.6); B CLAHE s1 + digit+anchor 27/22/26/26/23 (24.8);
  C = B + digit templates as 3rd combiner input 25/20/23/23/18 (21.8); D CLAHE s1 + shipped digit 33/29/35/34/33 (32.8).
  Running: E ring-aligned s1 + digit+anchor + templates; F shipped s1 + digit+anchor + templates; G = F with tuned stage-1 SVM.
Planned rule (Techniques/choose.py): rank by mean fold mistakes, tie-break macro F1; best 3 + shipped get scored ONCE on the 5 split tests and the outside test (GTSRB 2,250 clean + 2,250 damaged).
Questions (answer in <= 30 lines): (1) is the rule sound, and should a simpler candidate be preferred when within ~1 mistake/split? (2) Is anything here implausible
or likely a leak (check full.py templates path: TemplateMatcher fitted on originals of the training part only)? (3) Anything cheap and promising still worth one more full run?
