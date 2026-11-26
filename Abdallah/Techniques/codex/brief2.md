Read-only code review. Files: Techniques/feats.py, Techniques/screen.py, Techniques/full.py, Techniques/round1.py, Techniques/round2.py
(they reuse exploration/common.py, exploration/opinions.py, pipeline/*, comparison/common.py, train.py).
Purpose: screening technique variants for a 5-class traffic-sign classifier on 5 fixed splits with grouped 5-fold CV
(photos of one physical sign = one track stay together; augmented copies follow their source track; split test photos must never be used in screening).
full.py must reproduce train.fit_model (comparison/run_abdallah.py protocol) when given the 'shipped' config in Techniques/configs.json.
Find real bugs only: leakage across folds/tests, wrong fold logic, wrong metric ("outside_pair" = errors that are not a 20<->30 swap),
gamma multiplier maths in screen.fit_predict vs full.GammaSVC, multi-crop offset handling in feats.build (crop param semantics vs pipeline.features),
anything making full.py differ from train.fit_model for the shipped config, and thread-safety issues. Give file:line, the concrete failure, and a fix.
Be brief (max 40 lines). Do not edit files.
