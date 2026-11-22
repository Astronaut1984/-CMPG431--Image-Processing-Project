"""
classifier.py — the two-stage classifier that is saved inside model.joblib.

Stage 1: stage-1 features -> scaler -> PCA 192 -> RBF SVM, all 5 classes.
Stage 2: every image stage 1 calls Speed 20 or Speed 30 is re-decided. Two opinions are
         weighed by a small logistic model (the "combiner"):
           - stage 1's own Speed 20 vs 30 score (the part of its SVM that separates those two)
           - the score of a specialist SVM trained on those two classes, on digit features
         train.py fits the combiner on out-of-fold scores, so it learns how far to trust each.
"""

import numpy as np
from sklearn.decomposition import PCA
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from .config import PAIR, PCA_DIMS, SVM_C
from .features import digit_features, stage1_features


def make_svm(C=SVM_C, pca=PCA_DIMS):
    """scaler -> PCA -> RBF SVM. "balanced" weights stop the rare Speed 20 class being ignored.
    The randomized PCA solver is fixed on purpose: the automatic choice crashed under threads."""
    return make_pipeline(StandardScaler(),
                         PCA(n_components=pca, svd_solver="randomized", random_state=0),
                         SVC(C=C, gamma="scale", class_weight="balanced"))


def pair_score(stage1, X1):
    """Stage 1's own Speed 20 vs 30 score. A 5-class SVM is 10 two-class SVMs (one per pair of
    classes); this is the one trained on classes 0 and 1 only. Positive leans Speed 20."""
    svc = stage1[-1]
    old = svc.decision_function_shape
    svc.decision_function_shape = "ovo"                      # one column per pair; (0, 1) comes first
    try:
        return stage1.decision_function(X1)[:, 0]
    finally:
        svc.decision_function_shape = old


class TwoStageSignClassifier:
    def __init__(self, combiner):
        self.combiner = combiner          # logistic model: [stage-1 score, specialist score] -> 1 = Speed 30

    def fit(self, X1, y, X2, y2):
        """X1, y: stage-1 features of all training rows.
        X2, y2: digit features of the Speed 20 / Speed 30 rows only."""
        self.stage1 = make_svm().fit(X1, y)
        self.stage2 = make_svm().fit(X2, y2)
        return self

    def pair_scores(self, X1, X2):
        return np.c_[pair_score(self.stage1, X1), self.stage2.decision_function(X2)]

    def predict_features(self, X1, X2):
        pred = self.stage1.predict(X1).astype(int)
        routed = np.isin(pred, PAIR)                     # stage 1 said 20 or 30
        if routed.any():
            is30 = self.combiner.predict(self.pair_scores(X1[routed], X2[routed]))
            pred[routed] = np.where(is30 == 1, PAIR[1], PAIR[0])
        return pred

    def predict(self, images):
        """Raw BGR images in, labels 0-4 out."""
        X1 = np.stack([stage1_features(im) for im in images])
        X2 = np.stack([digit_features(im) for im in images])
        return self.predict_features(X1, X2)
