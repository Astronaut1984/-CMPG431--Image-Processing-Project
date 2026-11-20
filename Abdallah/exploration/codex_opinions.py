"""Speed 20/30 opinion based on regularized within-class whitening."""

from exploration.codex_s1 import color_hog, whiten_fit
from exploration.common import PAIR


def whiten_pair_score(model, X, rows):
    pca, transform, svc = model
    return svc.decision_function(pca.transform(X, rows) @ transform)


OPINIONS = {
    "codex_whiten_pair": dict(
        name="codex_whiten_pair",
        labels=PAIR,
        feature=color_hog,
        fit=whiten_fit,
        score=whiten_pair_score,
        about="Binary color-HOG RBF SVM with regularized within-class whitening",
    ),
}
