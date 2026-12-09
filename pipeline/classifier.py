"""
classifier.py — the digit templates (used by m2.py) and the previous pipeline F (submitted for Phase 0,
no longer shipped; model.joblib now holds m2.M2Classifier).

Pipeline F:

Stage 1: stage-1 features -> scaler -> PCA 192 -> RBF SVM, all 5 classes.
Stage 2: every image stage 1 calls Speed 20 or Speed 30 is re-decided. Three opinions are
         weighed by a small logistic model (the "combiner"):
           - stage 1's own Speed 20 vs 30 score (the part of its SVM that separates those two)
           - the score of a specialist SVM trained on those two classes, on the digit features
             (including the left digit aligned on the "0")
           - the digit templates: is the aligned left digit closer to a training "2" or "3"?
         train.py fits the combiner on out-of-fold scores, so it learns how far to trust each.
"""

import numpy as np
from sklearn.decomposition import PCA
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from .config import PAIR, PCA_DIMS, SPECIALIST_GAMMA, SVM_C
from .features import INK_DIMS, stage1_features, stage2_features


class ScaledGammaSVC(SVC):
    """RBF SVM whose gamma = mult x sklearn's "scale" value, 1 / (n_features * variance).
    mult > 1 makes each training photo's influence narrower (a more detailed boundary)."""

    def __init__(self, mult=1.0, C=SVM_C, class_weight="balanced"):
        super().__init__(C=C, kernel="rbf", class_weight=class_weight)
        self.mult = mult

    def fit(self, X, y, sample_weight=None):
        self.gamma = self.mult / (X.shape[1] * X.var())
        return super().fit(X, y, sample_weight)


def make_svm(C=SVM_C, pca=PCA_DIMS, gamma_mult=1.0):
    """scaler -> PCA -> RBF SVM. "balanced" weights stop the rare Speed 20 class being ignored.
    The randomized PCA solver is fixed on purpose: the automatic choice crashed under threads."""
    svm = (SVC(C=C, gamma="scale", class_weight="balanced") if gamma_mult == 1.0
           else ScaledGammaSVC(gamma_mult, C))
    return make_pipeline(StandardScaler(), PCA(n_components=pca, svd_solver="randomized", random_state=0), svm)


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


class DigitTemplates:
    """Compare the aligned left digit (12 x 16 thumbnail) with one template per training sign.

    A template = the median of the second half of that sign's photos (later frames are closer,
    so clearer). The distance lets the photo shift by 1 pixel and ignores the 2 worst of 12
    tiles, so a sticker or glare over part of the digit does not decide the answer.
    Score = (distance to the nearest "20") - (distance to the nearest "30"), x 10:
    positive leans Speed 30.
    """

    def __init__(self, ink, labels, groups):
        tracks, first = np.unique(groups, return_index=True)
        rows = [ink[groups == g] for g in tracks]
        self.templates = np.stack([np.median(r[len(r) // 2:], axis=0) for r in rows]).reshape(-1, 16, 12)
        self.is30 = labels[first] == 1

    def decision_function(self, ink):
        scores = []
        for batch in np.array_split(ink.reshape(-1, 16, 12), max(1, (len(ink) + 15) // 16)):
            pad = np.pad(batch, ((0, 0), (1, 1), (1, 1)), mode="constant")
            best = np.full((len(batch), len(self.templates)), np.inf)
            for y in range(3):                                     # every shift of -1, 0, +1 pixel
                for x in range(3):
                    shifted = pad[:, y:y + 16, x:x + 12]
                    residual = np.abs(shifted[:, None] - self.templates)
                    tiles = residual.reshape(len(batch), len(self.templates), 4, 4, 3, 4).mean(axis=(3, 5))
                    tiles = tiles.reshape(len(batch), len(self.templates), 12)
                    distance = np.partition(tiles, 9, axis=2)[..., :10].mean(axis=2)   # drop the 2 worst tiles
                    np.minimum(best, distance, out=best)
            scores.append((best[:, ~self.is30].min(axis=1) - best[:, self.is30].min(axis=1)) * 10)
        return np.concatenate(scores)


class TwoStageSignClassifier:
    def __init__(self, combiner):
        self.combiner = combiner          # logistic model: [stage 1, specialist, templates] -> 1 = Speed 30

    def fit(self, X1, y, X2, y2, g2, original2):
        """X1, y: stage-1 features of all training rows.
        X2, y2, g2: stage-2 features, labels and signs of the Speed 20 / Speed 30 rows only.
        original2: which of those rows are original photos (the templates use only those)."""
        self.stage1 = make_svm().fit(X1, y)
        self.stage2 = make_svm(gamma_mult=SPECIALIST_GAMMA).fit(X2[:, :-INK_DIMS], y2)
        self.templates = DigitTemplates(X2[original2, -INK_DIMS:], y2[original2], g2[original2])
        return self

    def pair_scores(self, X1, X2):
        return np.c_[pair_score(self.stage1, X1),
                     self.stage2.decision_function(X2[:, :-INK_DIMS]),
                     self.templates.decision_function(X2[:, -INK_DIMS:])]

    def predict_features(self, X1, X2_of):
        """X2_of(rows) -> stage-2 features of those rows (only the routed rows are computed)."""
        pred = self.stage1.predict(X1).astype(int)
        routed = np.flatnonzero(np.isin(pred, PAIR))     # stage 1 said 20 or 30
        if len(routed):
            is30 = self.combiner.predict(self.pair_scores(X1[routed], X2_of(routed)))
            pred[routed] = np.where(is30 == 1, PAIR[1], PAIR[0])
        return pred

    def predict(self, images):
        """Raw BGR images in, labels 0-4 out."""
        X1 = np.stack([stage1_features(im) for im in images])
        return self.predict_features(X1, lambda rows: np.stack([stage2_features(images[i]) for i in rows]))
