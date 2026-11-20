"""Give the Speed 20/30 referee a second digit opinion aligned on the shared zero."""

import json
import time
from unittest.mock import patch

import cv2
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold

import train
from pipeline import features
from pipeline.classifier import TwoStageSignClassifier, make_svm, pair_score
from pipeline.config import COMBINER_C, CROP, PAIR
from pipeline.images import prepare_sign
from research import fold_experiment as experiment

BASE_DIGIT_DIMS = 4260
ANCHOR_HOG = features._hog((24, 32), cell=4, bins=9)
CLOSING_KERNEL = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13))


def zero_templates():
    templates = []
    for w, h in ((13, 23), (15, 27), (17, 31)):
        y, x = np.mgrid[-h // 2 + 1:h // 2 + 1, -w // 2 + 1:w // 2 + 1].astype(np.float32)
        radius = np.hypot(x / (w * .33), y / (h * .42))
        template = np.exp(-.5 * ((radius - 1.0) / .22) ** 2)
        templates.append(template.astype(np.float32))
    return templates


ZERO_TEMPLATES = zero_templates()


def left_ink(img, crop):
    sign = prepare_sign(img, 64, crop, cv2.INTER_CUBIC)
    gray = cv2.cvtColor(sign, cv2.COLOR_BGR2GRAY)
    ink = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, CLOSING_KERNEL).astype(np.float32)
    right = ink[12:54, 30:58]
    best = (.28, 42.0, 33.0, 1.0)
    for template in ZERO_TEMPLATES:
        h, w = template.shape
        scores = cv2.matchTemplate(right, template, cv2.TM_CCOEFF_NORMED)
        yy, xx = np.indices(scores.shape)
        cx, cy = xx + 30 + w // 2, yy + 12 + h // 2
        # Prefer reasonable geometry when an occluder also resembles a ring.
        scores -= .002 * ((cx - 42) ** 2 + (cy - 33) ** 2)
        _, score, _, (x, y) = cv2.minMaxLoc(scores)
        if score > best[0]:
            best = (score, float(cx[y, x]), float(cy[y, x]), h / 27.0)
    _, cx, cy, scale = best
    left = cx - 17 * scale
    sampling = np.float32([[scale, 0, left - 11.5 * scale], [0, scale, cy - 15.5 * scale]])
    aligned = cv2.warpAffine(ink, sampling, (24, 32), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
    return np.clip(aligned / max(4.0, np.percentile(aligned, 95)), 0, 1)


def digit_features(img, crop=CROP):
    aligned = left_ink(img, crop)
    hog = ANCHOR_HOG.compute(np.uint8(aligned * 255)).ravel()
    thumb = cv2.resize(aligned, (12, 16), interpolation=cv2.INTER_AREA)
    row_profiles = thumb.reshape(16, 3, 4).mean(axis=2)
    col_profiles = thumb.reshape(4, 4, 12).mean(axis=1)
    return np.concatenate([features.digit_features(img, crop), hog, thumb.ravel(),
                           row_profiles.ravel(), col_profiles.ravel()]).astype(np.float32)


class AnchorClassifier(TwoStageSignClassifier):
    def __init__(self, combiner, digit_extractor=digit_features):
        super().__init__(combiner)
        self.digit_extractor = digit_extractor

    def pair_scores(self, X1, X2):
        scores = super().pair_scores(X1, X2[:, :BASE_DIGIT_DIMS])
        return np.c_[scores, self.anchor.decision_function(X2[:, BASE_DIGIT_DIMS:])]

    def predict(self, images):
        X1 = np.stack([features.stage1_features(image) for image in images])
        X2 = np.stack([self.digit_extractor(image) for image in images])
        return self.predict_features(X1, X2)


def specialist_scores(X2, Y, tr, te):
    original = make_svm().fit(X2[tr, :BASE_DIGIT_DIMS], Y[tr])
    anchor = make_svm(pca=128).fit(X2[tr, BASE_DIGIT_DIMS:], Y[tr])
    return np.c_[original.decision_function(X2[te, :BASE_DIGIT_DIMS]),
                 anchor.decision_function(X2[te, BASE_DIGIT_DIMS:])]


def fit_referee(X1, X2, Y, G, y, groups, auxiliary):
    """Fit the standard referee with one added out-of-fold opinion."""
    pair = np.isin(Y, PAIR)
    orig = np.flatnonzero(np.isin(y, PAIR))
    inner_scores, inner_labels = [], []
    cv = StratifiedGroupKFold(5, shuffle=True, random_state=0)
    for _, test in cv.split(orig, y[orig], groups[orig]):
        rows = orig[test]
        keep = ~np.isin(G, groups[rows])
        judge = make_svm().fit(X1[keep], Y[keep])
        take = keep & pair
        specialist = make_svm().fit(X2[take, :BASE_DIGIT_DIMS], Y[take])
        digits = specialist.decision_function(X2[rows, :BASE_DIGIT_DIMS])
        added = auxiliary(X2[rows, BASE_DIGIT_DIMS:], keep)
        inner_scores.append(np.c_[pair_score(judge, X1[rows]), digits, added])
        inner_labels.append(y[rows])
    return LogisticRegression(C=COMBINER_C).fit(np.vstack(inner_scores), np.concatenate(inner_labels))


def fit_model(X1, X2, Y, G, y, groups):
    pair = np.isin(Y, PAIR)

    def anchor_scores(values, keep):
        take = keep & pair
        anchor = make_svm(pca=128).fit(X2[take, BASE_DIGIT_DIMS:], Y[take])
        return anchor.decision_function(values)

    referee = fit_referee(X1, X2, Y, G, y, groups, anchor_scores)
    model = AnchorClassifier(referee).fit(X1, Y, X2[pair, :BASE_DIGIT_DIMS], Y[pair])
    model.anchor = make_svm(pca=128).fit(X2[pair, BASE_DIGIT_DIMS:], Y[pair])
    return model


def pair_screen(data, seed):
    """Compare the original specialist with the anchor on only true 20s/30s."""
    started = time.monotonic()
    out_dir = experiment.RESULTS / "yellow_and_2030"
    out_dir.mkdir(exist_ok=True)
    out = out_dir / f"digit_anchor_pair_s{seed}.json"
    if out.exists():
        raise FileExistsError(out)
    images, y, groups, _ = experiment.load_fold_photos(data, PAIR)
    src, extra, _ = train.build_augmented(images, y)
    batches = [(images, CROP), (extra, CROP), *((images, c) for c in train.MULTI_CROPS)]
    X2 = np.vstack([train.extract(ims, lambda image: digit_features(image, crop)) for ims, crop in batches])
    Y, G = np.r_[y, y[src], y, y], np.r_[groups, groups[src], groups, groups]
    shuffle = next(sh for sh in experiment.frozen_shuffles() if sh["seed"] == seed)
    fold_of = np.array([shuffle["fold_of_track"][g] for g in groups])
    predicted = np.empty((len(y), 3), dtype=int)
    for f in range(1, 6):
        val = np.flatnonzero(fold_of == f)
        keep = ~np.isin(G, groups[val])
        scores = specialist_scores(X2, Y, keep, val)
        predicted[val, :2] = scores > 0
        predicted[val, 2] = scores.mean(axis=1) > 0
        print(f"pair screen fold {f} ({time.monotonic() - started:.0f}s)", flush=True)
    report = {name: train.metrics(y, p) for name, p in zip(("original", "anchor", "equal_blend"), predicted.T)}
    report.update(seed=seed, photos=len(y), elapsed_seconds=time.monotonic() - started)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    for name in ("original", "anchor", "equal_blend"):
        cm = report[name]["confusion_matrix"]
        print(f"{name}: {report[name]['errors']} errors ({cm[0][1]} 20->30, {cm[1][0]} 30->20)")


def main():
    parser = experiment.arguments(__doc__)
    parser.add_argument("--pair-screen", action="store_true")
    args = parser.parse_args()
    if args.pair_screen:
        pair_screen(args.data, args.shuffle if args.shuffle is not None else 0)
        return
    with patch.object(train, "digit_features", digit_features), patch.object(train, "fit_model", fit_model):
        experiment.run(args.data, "digit_anchor", "Referee with a zero-aligned digit opinion", args.shuffle)


if __name__ == "__main__":
    main()
