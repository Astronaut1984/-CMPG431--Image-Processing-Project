"""
classifier.py — the two-stage classifier that is saved inside model.joblib.

Stage 1: stage-1 features -> scaler -> PCA 192 -> RBF SVM, all 5 classes.
Stage 2: every image stage 1 calls Speed 20 or Speed 30 is re-decided by a second SVM
         that was trained only on those two classes, on digit features. It says
         Speed 20 when its score is below `threshold` (picked by cross-validation in train.py).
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


class TwoStageSignClassifier:
    def __init__(self, threshold=0.0):
        self.threshold = threshold

    def fit(self, X1, y, X2, y2):
        """X1, y: stage-1 features of all training rows.
        X2, y2: digit features of the Speed 20 / Speed 30 rows only."""
        self.stage1 = make_svm().fit(X1, y)
        self.stage2 = make_svm().fit(X2, y2)
        return self

    def predict_features(self, X1, X2):
        pred = self.stage1.predict(X1).astype(int)
        routed = np.isin(pred, PAIR)                     # stage 1 said 20 or 30
        if routed.any():
            score = self.stage2.decision_function(X2[routed])     # < 0 leans Speed 20
            pred[routed] = np.where(score < self.threshold, PAIR[0], PAIR[1])
        return pred

    def predict(self, images):
        """Raw BGR images in, labels 0-4 out."""
        X1 = np.stack([stage1_features(im) for im in images])
        X2 = np.stack([digit_features(im) for im in images])
        return self.predict_features(X1, X2)
