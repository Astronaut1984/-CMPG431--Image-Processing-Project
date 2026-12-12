"""
m2.py — the M2 classifier (submitted 10 Dec 2026).

Stage 1 (all 7 classes): an RBF SVM on the 4,544 stage-1 numbers picks the class.
Stage 2 (only images stage 1 calls Speed 20 or Speed 30): four digit readers each give an opinion,
and a logistic "judge" weighs them (plus stage 1's own 20-vs-30 opinion) into the final 20 / 30:

    reader            features                                         preparation          trained on
    digit SVM         Ali / George digit features (7,824)              standardise, PCA 96  photos + copies + crops
    QDA               left-digit HOG + aligned digit + thumbnail (1,932) standardise, PCA 32  same, minus the "rare" copies
    MLP (1 layer, 32) digit_features + aligned digit (5,808)          std, PCA 32, std     photos + copies + crops
    templates         aligned 12 x 16 digit thumbnail (192)             -                    original photos only

The judge is fitted on honest scores: inside the training photos, each reader is refitted on 2/3 of the
signs and scores the other third (3 sign-grouped folds), so the judge learns how much to trust each reader
on signs it never saw.
"""

import numpy as np
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import QuadraticDiscriminantAnalysis
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from .classifier import DigitTemplates
from .config import PAIR
from .features import pair_features, stage1_features

CAP = float(np.log((1 - 1e-4) / 1e-4))     # a reader's confidence is capped at 99.99% (log-odds +-9.21)
JUDGE_C = 1.0
INNER_FOLDS = 3

STAGE1 = dict(view="s1", prep=["std", "pca:192"], family="svm", C=10.0, gmult=1.0, class_weight="balanced", policy="A")
READERS = [
    dict(name="digit SVM", view="ag", prep=["std", "pca:96"], family="svm", C=1.0, gmult=1.0, class_weight=None, policy="A"),
    dict(name="QDA", view="lai", prep=["std", "pca:32"], family="qda", reg=0.5, policy="B"),
    dict(name="MLP", view="D", prep=["std", "pca:32", "std"], family="mlp", hidden=(32,), alpha=3.0, policy="A"),
    dict(name="templates", view="ink", prep=[], family="tmpl", policy="O"),
]


def view(name, s2, ag):
    """The columns each reader reads, cut from the two pair feature matrices (6,000 and 7,824 numbers)."""
    if name == "ag":
        return ag
    if name == "D":
        return s2[:, :5808]
    if name == "lai":
        return np.hstack([s2[:, :432], s2[:, 4260:6000]])
    if name == "ink":
        return s2[:, 5808:6000]
    raise ValueError(name)


class Prep:
    def __init__(self, steps):
        self.steps = steps

    def fit_transform(self, X, y):
        self.fitted = []
        for s in self.steps:
            name, _, arg = s.partition(":")
            if name == "std":
                m = StandardScaler(copy=False)
            else:
                m = PCA(min(int(arg), X.shape[1], X.shape[0] - 1), copy=False,
                        svd_solver="randomized", random_state=0)
            X = np.asarray(m.fit_transform(X, y), np.float32)
            self.fitted.append(m)
        return X

    def transform(self, X):
        for m in self.fitted:
            X = np.asarray(m.transform(X, copy=True) if isinstance(m, StandardScaler) else m.transform(X),
                           np.float32)
        return X


class Member:
    """One reader (or stage 1): preparation + classifier, and its score column(s)."""

    def __init__(self, spec):
        self.spec = spec

    def fit(self, X, y, groups, y_orig):
        sp = self.spec
        self.prep = Prep(sp["prep"])
        Z = self.prep.fit_transform(X, y)
        f = sp["family"]
        if f == "svm":
            m = SVC(C=sp["C"], kernel="rbf", class_weight=sp["class_weight"], cache_size=300)
            m.set_params(gamma=sp["gmult"] / (Z.shape[1] * Z.var()))
        elif f == "qda":
            classes = np.unique(y)
            m = QuadraticDiscriminantAnalysis(reg_param=sp["reg"], priors=np.array([np.mean(y_orig == c) for c in classes]))
        elif f == "mlp":
            m = MLPClassifier(sp["hidden"], alpha=sp["alpha"], learning_rate_init=1e-3, max_iter=250, batch_size=128,
                              early_stopping=False, random_state=0)
        else:
            m = None
        self.model = DigitTemplates(np.asarray(Z, np.float32), y, groups) if f == "tmpl" else m.fit(Z, y)
        return self

    def raw_scores(self, X):
        """Rounded to 4 decimals, as in the experiments that chose this model."""
        Z = self.prep.transform(X)
        f, m = self.spec["family"], self.model
        if f in ("qda", "mlp"):
            s = np.maximum(np.asarray(m.predict_log_proba(Z), np.float64), -700)
        elif f == "tmpl":
            s = np.asarray(m.decision_function(np.asarray(Z, np.float32)), np.float32)[:, None]
        else:
            s = np.asarray(m.decision_function(Z), np.float32)
            if s.ndim == 1:
                s = s[:, None]
            elif len(m.classes_) > 2:                           # stage 1: add its own Speed 20 vs 30 machine
                m.decision_function_shape = "ovo"
                try:
                    pm = np.asarray(m.decision_function(Z), np.float32)[:, :1]
                finally:
                    m.decision_function_shape = "ovr"
                s = np.hstack([s, pm])
        return np.round(np.asarray(s, np.float32), 4)

    def opinion(self, X):
        """One column, positive = Speed 30."""
        S = np.asarray(self.raw_scores(X), np.float64)
        f = self.spec["family"]
        if self.spec["view"] == "s1":                         # last column: 20-vs-30, positive for 20
            return -S[:, -1:]
        if f in ("qda", "mlp"):
            return np.clip(S[:, 1] - S[:, 0], -CAP, CAP)[:, None]
        return S[:, :1]

    def predict(self, X):
        return np.asarray(self.model.predict(self.prep.transform(X))).ravel().astype(int)


class Judge:
    def fit(self, cols, is30):
        X = np.hstack(cols)
        self.sc = StandardScaler().fit(X)
        self.m = LogisticRegression(C=JUDGE_C, max_iter=5000).fit(self.sc.transform(X), is30)
        return self

    def p30(self, cols):
        return self.m.predict_proba(self.sc.transform(np.hstack(cols)))[:, 1]


# ----------------------------------------------------------------------------- training
class Rows:
    """Feature matrices of the training rows, built once by train.py.

    s1: stage-1 features of every original (O), copy (C) and 12% / 18% crop of the originals (K).
    s2 / ag: the two pair feature matrices of the Speed 20 / 30 originals, their copies, their crops.
    src / kind: source photo and kind ("defect", "ta", "rare") of every copy."""

    def __init__(self, y, groups, src, kind, s1, s2, ag):
        self.y, self.groups, self.src, self.kind = y, groups, src, kind
        self.s1 = s1                                         # dict O, C, K
        self.s2, self.ag = s2, ag                            # dicts O, C, K (pair photos only)
        self.pidx = np.flatnonzero(np.isin(y, PAIR))
        self.pce = np.flatnonzero(np.isin(src, self.pidx))

    def task(self, name):
        """(photo indices, their copies' positions in the copy list) of the s1 or pair task."""
        if name == "s1":
            return np.arange(len(self.y)), np.arange(len(self.src))
        return self.pidx, self.pce

    def matrices(self, view_name):
        if view_name == "s1":
            return self.s1
        return {k: view(view_name, self.s2[k], self.ag[k]) for k in ("O", "C", "K")}

    def train_rows(self, spec, task, rows):
        """Training matrix for the originals at positions `rows` of the task's photos, + copies / crops by policy."""
        idx, ce = self.task(task)
        M = self.matrices(spec["view"])
        trg = self.groups[idx][rows]
        parts, labs, grps = [(M["O"], rows)], [self.y[idx][rows]], [trg]
        pol = spec["policy"]
        if pol in ("A", "B"):
            csrc = self.src[ce]
            c = np.isin(self.groups[csrc], trg) & ((self.kind[ce] != "rare") if pol == "B" else True)
            ksrc = np.concatenate([idx, idx])
            k = np.isin(self.groups[ksrc], trg)
            parts += [(M["C"], np.flatnonzero(c)), (M["K"], np.flatnonzero(k))]
            labs += [self.y[csrc][c], self.y[ksrc][k]]
            grps += [self.groups[csrc][c], self.groups[ksrc][k]]
        X = np.empty((sum(len(selected) for _, selected in parts), M["O"].shape[1]), dtype=M["O"].dtype)
        offset = 0
        for matrix, selected in parts:
            # Bound the temporary created by indexing into a shared feature matrix.
            for start in range(0, len(selected), 256):
                chunk = selected[start:start + 256]
                X[offset:offset + len(chunk)] = matrix[chunk]
                offset += len(chunk)
        return X, np.concatenate(labs), np.concatenate(grps)

    def fit_member(self, spec, task, rows):
        idx, _ = self.task(task)
        X, y, g = self.train_rows(spec, task, rows)
        return Member(spec).fit(X, y, g, self.y[idx][rows])

    def inner_opinions(self, spec, task, rows):
        """Honest opinions of one member on the training originals `rows`: 3 sign-grouped folds."""
        idx, _ = self.task(task)
        M = self.matrices(spec["view"])
        photos, cols = [], []
        folds = StratifiedGroupKFold(INNER_FOLDS, shuffle=True, random_state=0)
        for a, b in folds.split(rows, self.y[idx][rows], self.groups[idx][rows]):
            m = self.fit_member(spec, task, rows[a])
            photos.append(idx[rows[b]])
            cols.append(m.opinion(M["O"][rows[b]]))
        return np.concatenate(photos), np.vstack(cols)


class M2Classifier:
    def fit(self, R, train_photos, log=print):
        """R: Rows; train_photos: boolean mask over the original photos (all True for the shipped model)."""
        s1_rows = np.flatnonzero(train_photos)
        p_rows = np.flatnonzero(train_photos[R.pidx])
        log("judge inputs: honest stage-1 opinions (3 folds)")
        ph1, op1 = R.inner_opinions(STAGE1, "s1", s1_rows)
        ref, cols = None, []
        for spec in READERS:
            log(f"judge inputs: honest {spec['name']} opinions (3 folds)")
            ph, op = R.inner_opinions(spec, "pair", p_rows)
            ref = ph if ref is None else ref
            assert np.array_equal(ref, ph)
            cols.append(op)
        pos = {p: i for i, p in enumerate(ph1)}
        cols = [op1[[pos[p] for p in ref]]] + cols
        self.judge = Judge().fit(cols, (R.y[ref] == PAIR[1]).astype(int))
        log("final stage 1 and readers on all training photos")
        self.stage1 = R.fit_member(STAGE1, "s1", s1_rows)
        self.readers = [R.fit_member(spec, "pair", p_rows) for spec in READERS]
        return self

    def p30(self, X1, S2, AG):
        cols = [self.stage1.opinion(X1)] + [m.opinion(view(m.spec["view"], S2, AG)) for m in self.readers]
        return self.judge.p30(cols)

    def predict_features(self, X1, pair_of):
        """pair_of(rows) -> (S2, AG) of those rows (only images stage 1 calls 20 / 30 are computed)."""
        pred = self.stage1.predict(X1)
        routed = np.flatnonzero(np.isin(pred, PAIR))
        if len(routed):
            S2, AG = pair_of(routed)
            pred[routed] = np.where(self.p30(X1[routed], S2, AG) > 0.5, PAIR[1], PAIR[0])
        return pred

    def predict(self, images):
        """Raw BGR images in, labels 0-6 out."""
        X1 = np.stack([stage1_features(im) for im in images])

        def pair_of(rows):
            f = [pair_features(images[i]) for i in rows]
            return np.stack([a for a, _ in f]), np.stack([b for _, b in f])
        return self.predict_features(X1, pair_of)
