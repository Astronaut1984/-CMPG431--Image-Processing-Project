"""
pipeline — the final traffic-sign classifier: everything predict.py and train.py use.

    config.py      every setting, in one place
    images.py      read an image, crop the border, the redness colour map
    features.py    stage-1 features (whole sign) and stage-2 features (the digits)
    classifier.py  the two-stage classifier saved in model.joblib
    augment.py     extra training images: jitter, the brief's defects and realistic ones
    data.py        load the labelled training set, with the track of each image
    training.py    augmented copies and parallel feature extraction

How each choice was made: pipeline_explained.ipynb and README.md.
"""
