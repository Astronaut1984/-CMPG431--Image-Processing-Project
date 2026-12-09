"""
pipeline — the final traffic-sign classifier: everything predict.py and train.py use.

    config.py      every setting, in one place
    images.py      read an image, crop the border, the redness colour map
    features.py    stage-1 features (whole sign) and the digit features of the Speed 20 / 30 readers
    m2.py          the classifier saved in model.joblib: stage 1, four digit readers and a judge
    classifier.py  the digit templates used by m2.py (and the previous pipeline F, no longer shipped)
    augment.py     extra training images: jitter and homemade defects
    ta_damage.py   extra training images with the TA's own measured damage (ta_damage_pool.json.gz)
    data.py        load the labelled training set, with the track of each image
    training.py    training copies and parallel feature extraction

How each choice was made: pipeline_explained.ipynb and README.md.
"""
