"""Match the aligned left digit against training-track templates with occlusion tolerance."""

import json
import time
from unittest.mock import patch

import cv2
import numpy as np

import train
from pipeline import features
from pipeline.classifier import make_svm
from pipeline.config import CROP, PAIR
from research import exp_digit_anchor as anchor, fold_experiment as experiment

BASE = anchor.BASE_DIGIT_DIMS


def template_features(img, crop=CROP):
    ink = anchor.left_ink(img, crop)
    thumb = cv2.resize(ink, (12, 16), interpolation=cv2.INTER_AREA)
    return np.concatenate([features.digit_features(img, crop), thumb.ravel()]).astype(np.float32)


class TemplateMatcher:
    def __init__(self, ink, labels, groups):
        # Cap near-duplicates at one template per physical sign. Clearer, larger
        # source frames usually occur later in the acquisition sequence.
        tracks, first = np.unique(groups, return_index=True)
        rows = [ink[groups == group] for group in tracks]
        self.templates = np.stack([np.median(r[len(r) // 2:], axis=0) for r in rows]).reshape(-1, 16, 12)
        self.is30 = labels[first] == 1

    def decision_function(self, ink):
        scores = []
        for batch in np.array_split(ink.reshape(-1, 16, 12), max(1, (len(ink) + 15) // 16)):
            pad = np.pad(batch, ((0, 0), (1, 1), (1, 1)), mode="constant")
            best = np.full((len(batch), len(self.templates)), np.inf)
            for y in range(3):
                for x in range(3):
                    shifted = pad[:, y:y + 16, x:x + 12]
                    residual = np.abs(shifted[:, None] - self.templates)
                    tiles = residual.reshape(len(batch), len(self.templates), 4, 4, 3, 4).mean(axis=(3, 5))
                    # Let the two worst tiles be occluded. Both classes get the same allowance.
                    tiles = tiles.reshape(len(batch), len(self.templates), 12)
                    distance = np.partition(tiles, 9, axis=2)[..., :10].mean(axis=2)
                    np.minimum(best, distance, out=best)
            dist20 = best[:, ~self.is30].min(axis=1)
            dist30 = best[:, self.is30].min(axis=1)
            scores.append((dist20 - dist30) * 10)
        return np.concatenate(scores)


def fit_model(X1, X2, Y, G, y, groups):
    pair = np.isin(Y, PAIR)
    orig = np.isin(y, PAIR)

    def templates(mask):
        return TemplateMatcher(X2[:len(y)][mask, BASE:], y[mask], groups[mask])

    def template_scores(values, keep):
        return templates(orig & keep[:len(y)]).decision_function(values)

    referee = anchor.fit_referee(X1, X2, Y, G, y, groups, template_scores)
    model = anchor.AnchorClassifier(referee, template_features).fit(X1, Y, X2[pair, :BASE], Y[pair])
    model.anchor = templates(orig)
    return model


def pair_screen(data, seed):
    started = time.monotonic()
    out_dir = experiment.RESULTS / "yellow_and_2030"
    out_dir.mkdir(exist_ok=True)
    out = out_dir / f"digit_templates_pair_s{seed}.json"
    if out.exists():
        raise FileExistsError(out)
    images, y, groups, _ = experiment.load_fold_photos(data, PAIR)
    src, extra, _ = train.build_augmented(images, y)
    original = train.extract(images, template_features)
    batches = [(extra, CROP), *((images, c) for c in train.MULTI_CROPS)]
    other = [train.extract(ims, lambda im: features.digit_features(im, crop)) for ims, crop in batches]
    X2 = np.vstack([original[:, :BASE], *other])
    Y, G = np.r_[y, y[src], y, y], np.r_[groups, groups[src], groups, groups]
    shuffle = next(sh for sh in experiment.frozen_shuffles() if sh["seed"] == seed)
    fold_of = np.array([shuffle["fold_of_track"][g] for g in groups])
    predicted = np.empty((len(y), 3), dtype=int)
    for f in range(1, 6):
        val = fold_of == f
        keep = ~np.isin(G, groups[val])
        specialist = make_svm().fit(X2[keep], Y[keep])
        matcher = TemplateMatcher(original[~val, BASE:], y[~val], groups[~val])
        original_scores = specialist.decision_function(original[val, :BASE])
        matching_scores = matcher.decision_function(original[val, BASE:])
        predicted[val] = np.c_[original_scores, matching_scores, (original_scores + matching_scores)] > 0
        print(f"pair screen fold {f} ({time.monotonic() - started:.0f}s)", flush=True)
    report = {name: train.metrics(y, p) for name, p in zip(("original", "templates", "blend"), predicted.T)}
    report.update(seed=seed, photos=len(y), elapsed_seconds=time.monotonic() - started)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    for name in ("original", "templates", "blend"):
        cm = report[name]["confusion_matrix"]
        print(f"{name}: {report[name]['errors']} errors ({cm[0][1]} 20->30, {cm[1][0]} 30->20)")


def main():
    parser = experiment.arguments(__doc__)
    parser.add_argument("--pair-screen", action="store_true")
    args = parser.parse_args()
    if args.pair_screen:
        pair_screen(args.data, args.shuffle if args.shuffle is not None else 0)
        return
    with patch.object(train, "digit_features", template_features), patch.object(train, "fit_model", fit_model):
        experiment.run(args.data, "digit_templates", "Referee with occlusion-tolerant digit templates", args.shuffle)


if __name__ == "__main__":
    main()
