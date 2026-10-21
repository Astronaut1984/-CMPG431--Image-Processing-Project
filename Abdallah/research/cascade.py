"""
cascade.py — the research version of the two-stage classifier, with every option the
experiments tried. With s1="s1_signed_lbp", s2="digit_v2", pca1=pca2=192 it is the same
model as pipeline.classifier.TwoStageSignClassifier.

Stage 1 : StandardScaler (+ optional PCA) + SVM on whole-sign features, all 5 classes.
Stage 2 : a specialist SVM on zoomed-in features that re-decides every image stage 1
          put into one of the confusable classes (`spec`).
          - binary spec (0, 1): Speed 20 vs 30, decision score vs a tuned threshold
          - larger spec, e.g. (0, 1, 2): plain multi-class prediction
It works on precomputed feature matrices, so augmented copies are reused across experiments.
"""

import numpy as np
from sklearn.decomposition import PCA
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC, LinearSVC


def make_svm(C=10.0, gamma="scale", kind="rbf", pca=None):
    steps = [StandardScaler()]
    if pca:
        steps.append(PCA(n_components=pca, svd_solver="randomized", random_state=0))   # explicit: "auto" may pick covariance_eigh, which crashed under threads
    if kind == "linear":
        steps.append(LinearSVC(C=C, class_weight="balanced", max_iter=20000))
    else:
        steps.append(SVC(C=C, gamma=gamma, class_weight="balanced"))
    return make_pipeline(*steps)


class Cascade:
    def __init__(self, spec=(0, 1), C1=10.0, C2=10.0, kind1="rbf", pca1=None, pca2=None,
                 threshold=0.0, use_stage2=True, g1="scale", g2="scale"):
        self.spec = tuple(spec)
        self.C1, self.C2, self.g1, self.g2 = C1, C2, g1, g2
        self.kind1, self.pca1, self.pca2 = kind1, pca1, pca2
        self.threshold = threshold      # binary spec: score below this -> first class
        self.use_stage2 = use_stage2

    def fit(self, X1, y, X2=None, y2=None):
        self.stage1 = make_svm(self.C1, self.g1, self.kind1, self.pca1).fit(X1, y)
        if self.use_stage2:
            self.stage2 = make_svm(self.C2, self.g2, "rbf", self.pca2).fit(X2, y2)
        return self

    def stage2_score(self, X2):
        """Binary spec only: >0 means spec[1] (Speed 30), <0 means spec[0] (Speed 20)."""
        return self.stage2.decision_function(X2)

    def predict_features(self, X1, X2=None):
        pred = self.stage1.predict(X1).astype(int)
        if self.use_stage2:
            routed = np.isin(pred, self.spec)
            if routed.any():
                if len(self.spec) == 2:
                    a, b = self.spec
                    pred[routed] = np.where(self.stage2_score(X2[routed]) < self.threshold, a, b)
                else:
                    pred[routed] = self.stage2.predict(X2[routed]).astype(int)
        return pred
