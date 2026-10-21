"""
model.py — the two-stage classifier saved inside model.joblib.

Stage 1 : StandardScaler + RBF-SVM on stage-1 features, all 5 classes.
Stage 2 : StandardScaler + RBF-SVM on digit features, trained only on
          Speed 20 (label 0) vs Speed 30 (label 1). It re-decides every image
          that stage 1 called 0 or 1.

predict() takes raw BGR images (not features) so predict.py stays tiny.
"""

import numpy as np
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

import features as F


def make_svm(C=10.0, gamma="scale"):
    return make_pipeline(StandardScaler(), SVC(C=C, gamma=gamma, class_weight="balanced"))


class TwoStageSignClassifier:
    def __init__(self, C1=10.0, C2=10.0, threshold=0.0, use_stage2=True, g1="scale", g2="scale"):
        self.C1, self.C2, self.g1, self.g2 = C1, C2, g1, g2
        self.threshold = threshold      # stage-2 score below this -> Speed 20
        self.use_stage2 = use_stage2

    # X1/X2 are precomputed feature matrices (training is done on features so
    # augmented copies can be reused across experiments)
    def fit(self, X1, y, X2=None, y2=None):
        self.stage1 = make_svm(self.C1, self.g1).fit(X1, y)
        if self.use_stage2:
            self.stage2 = make_svm(self.C2, self.g2).fit(X2, y2)
        return self

    def stage2_score(self, X2):
        """>0 means Speed 30, <0 means Speed 20 (SVM decision value)."""
        return self.stage2.decision_function(X2)

    def predict_features(self, X1, X2=None):
        pred = self.stage1.predict(X1).astype(int)
        if self.use_stage2:
            speed = np.isin(pred, (0, 1))
            if speed.any():
                pred[speed] = np.where(self.stage2_score(X2[speed]) < self.threshold, 0, 1)
        return pred

    def predict(self, images):
        X1 = np.stack([F.stage1_features(im) for im in images])
        X2 = np.stack([F.stage2_features(im) for im in images]) if self.use_stage2 else None
        return self.predict_features(X1, X2)
