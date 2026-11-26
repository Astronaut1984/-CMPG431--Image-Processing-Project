**1) Selection rule: reasonable for development, with qualifications.**

- Freeze the winner **before** test scoring; report the other finalists as comparisons. Choosing among them using test results makes those tests part of selection. [scikit-learn guidance](https://scikit-learn.org/stable/auto_examples/model_selection/plot_nested_cross_validation_iris.html)
- Yes, prefer simplicity within roughly one mistake/split; treat that as a practical tolerance, not statistical significance. The five splits overlap heavily.
- **Implementation gap:** [choose.py:37](/G:/Study/CMP31/Image%20Processing/Project/-CMPG431--Image-Processing-Project/Abdallah/Techniques/choose.py:37) sorts strictly by errors/F1; it never applies the documented simplicity preference.
- Pool sizes differ: 5,910 versus 5,550 photos. Check whether ranking by mean error rate changes anything.
- C beats A by 1.8 mistakes/split, but wins only 3/5 splits: promising, not decisive.

**2) Results look plausible; the main concern is evaluation reuse.**

- **Template fitting looks clean:** [full.py:130](/G:/Study/CMP31/Image%20Processing/Project/-CMPG431--Image-Processing-Project/Abdallah/Techniques/full.py:130) excludes held-out groups and their copies before fitting inner models/templates; templates use originals only. Outer fitting also restricts training groups. Scaler/PCA fitting is local.
- I independently confirmed shipped predictions exactly match the recorded baseline on all five splits.
- **Important:** every split-test track appears in another selected split’s CV pool: 35/35 for ali_08, 47/47 for each remaining split. Those five tests therefore are **not globally untouched confirmation sets** after pooled selection.
- Existing `exploration/results/final_*.json` also contain outside-test predictions for related pipelines. If those outcomes informed this search, the outside set is reused too.
- SVM success and anchor/template gains are credible. Screening gains needn’t survive augmentation and the combiner. Clean/damaged outside images are paired, not 4,500 independent observations.

**3) One cheap additional run:** A with `"combiner": "specialist"`.

- Already supported; keeps stage-1 routing and lets digit+anchor decide 20/30 directly.
- Skips five inner fits per outer fit, testing whether the combiner earns its complexity.
- Finish E/F/G first, then stop expanding the search.

Reviewed code, verified baseline agreement and split overlap; changed no files.