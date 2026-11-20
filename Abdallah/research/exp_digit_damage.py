"""Train the Speed 20/30 specialist on small signs with staff-like damage."""

import csv
import json
import time
from unittest.mock import patch

import cv2
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold

import train
from pipeline.augment import jitter
from pipeline.classifier import TwoStageSignClassifier, make_svm, pair_score
from pipeline.config import COMBINER_C, PAIR
from pipeline.features import digit_features
from research import fold_experiment as experiment


def damaged_copy(image, rng, kind):
    image = jitter(image, rng)
    h, w = image.shape[:2]
    ratio = min(1.0, rng.uniform(20, 34) / min(h, w))
    image = cv2.resize(image, (round(w * ratio), round(h * ratio)), interpolation=cv2.INTER_AREA)
    h, w = image.shape[:2]
    side = min(h, w)
    yy, xx = np.ogrid[:h, :w]
    cx, cy = rng.uniform(.26, .56) * w, rng.uniform(.35, .65) * h
    if kind == "polygon":
        angle = np.linspace(0, 2 * np.pi, 8, endpoint=False) + rng.uniform(0, 2 * np.pi)
        radius = rng.uniform(.13, .31, size=8) * side
        xy = np.c_[cx + radius * np.cos(angle), cy + radius * np.sin(angle)].round().astype(np.int32)
        mask = cv2.fillPoly(np.zeros((h, w), np.uint8), [xy], 1)
        output = image * (1 - rng.uniform(.575, .774) * mask[..., None])
    elif kind == "glare":
        distance = np.hypot(xx - cx, yy - cy) / side
        halo = rng.uniform(.2, .5) * (distance < rng.uniform(.65, .9))
        core = rng.uniform(.2, .65) * (distance < rng.uniform(.12, .32))
        opacity = 1 - (1 - halo) * (1 - core)
        output = image + (255.0 - image) * opacity[..., None]
    else:
        mask = np.zeros((h, w), np.uint8)
        angle = np.deg2rad(rng.uniform(50, 135))
        direction = np.array([np.cos(angle), np.sin(angle)])
        for _ in range(int(rng.integers(5, 19))):
            x, y = np.array([w, h]) * rng.random(2)
            d = direction * rng.uniform(.05, .23) * side / 2
            start = tuple(np.rint([x, y] - d).astype(int))
            end = tuple(np.rint([x, y] + d).astype(int))
            cv2.line(mask, start, end, 1)
        wet = cv2.boxFilter(mask, -1, (3, 3), normalize=False, borderType=cv2.BORDER_CONSTANT)
        output = np.minimum(217, .85 * image + 21.675 * wet[..., None])
    return np.uint8(np.rint(np.clip(output, 0, 255)))


def damage_rows(images, y, groups, names):
    with (experiment.RESULTS / "defect_labels.csv").open(encoding="utf-8", newline="") as source:
        clean = {row["file_name"] for row in csv.DictReader(source) if row["clean"] == "1"}
    rng = np.random.default_rng(20261120)
    features, labels, tracks = [], [], []
    for image, label, group, name in zip(images, y, groups, names):
        if name in clean and min(image.shape[:2]) >= 32:
            for _ in range(3 if label == 0 else 1):
                for kind in ("polygon", "glare", "rain"):
                    features.append(digit_features(damaged_copy(image, rng, kind)))
                    labels.append(label)
                    tracks.append(group)
    return np.stack(features), np.array(labels), np.array(tracks)


def fit_specialist(X2, Y, G, extra):
    damage, labels, tracks = extra
    keep = np.isin(tracks, np.unique(G))
    return make_svm().fit(np.concatenate([X2, damage[keep]]), np.r_[Y, labels[keep]])


def fit_model(X1, X2, Y, G, y, groups, extra):
    pair = np.isin(Y, PAIR)
    orig = np.flatnonzero(np.isin(y, PAIR))
    scores, labels = [], []
    for _, te in StratifiedGroupKFold(5, shuffle=True, random_state=0).split(orig, y[orig], groups[orig]):
        rows = orig[te]
        keep = ~np.isin(G, groups[rows])
        stage1 = make_svm().fit(X1[keep], Y[keep])
        take = keep & pair
        stage2 = fit_specialist(X2[take], Y[take], G[take], extra)
        scores.append(np.c_[pair_score(stage1, X1[rows]), stage2.decision_function(X2[rows])])
        labels.append(y[rows])
    model = TwoStageSignClassifier(LogisticRegression(C=COMBINER_C).fit(np.vstack(scores), np.concatenate(labels)))
    model.stage1 = make_svm().fit(X1, Y)
    model.stage2 = fit_specialist(X2[pair], Y[pair], G[pair], extra)
    return model


def pair_screen(args, data, extra, started):
    images, y, groups, _ = data
    seed = args.shuffle if args.shuffle is not None else 0
    out = experiment.RESULTS / "yellow_and_2030" / f"digit_damage_pair_s{seed}.json"
    if out.exists():
        raise FileExistsError(out)
    src, augmented, _ = train.build_augmented(images, y)
    batches = [(images, .15), (augmented, .15), *((images, c) for c in train.MULTI_CROPS)]
    X2 = np.vstack([train.extract(ims, lambda image: digit_features(image, crop)) for ims, crop in batches])
    Y, G = np.r_[y, y[src], y, y], np.r_[groups, groups[src], groups, groups]
    shuffle = next(sh for sh in experiment.frozen_shuffles() if sh["seed"] == seed)
    fold_of = np.array([shuffle["fold_of_track"][g] for g in groups])
    pred = np.empty((len(y), 2), dtype=int)
    for f in range(1, 6):
        val = fold_of == f
        keep = ~np.isin(G, groups[val])
        old = make_svm().fit(X2[keep], Y[keep])
        damaged = fit_specialist(X2[keep], Y[keep], G[keep], extra)
        pred[val, :] = np.c_[old.predict(X2[:len(y)][val]), damaged.predict(X2[:len(y)][val])]
        print(f"pair screen fold {f} ({time.monotonic() - started:.0f}s)", flush=True)
    report = {name: train.metrics(y, p) for name, p in zip(("original", "damage"), pred.T)}
    report.update(seed=seed, photos=len(y), damage_rows=len(extra[1]), elapsed_seconds=time.monotonic() - started)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    for name in ("original", "damage"):
        cm = report[name]["confusion_matrix"]
        print(f"{name}: {report[name]['errors']} errors ({cm[0][1]} 20->30, {cm[1][0]} 30->20)")


def main():
    parser = experiment.arguments(__doc__)
    parser.add_argument("--pair-screen", action="store_true")
    args = parser.parse_args()
    started = time.monotonic()
    data = experiment.load_fold_photos(args.data, PAIR)
    extra = damage_rows(*data)
    print(f"{len(extra[1])} extra damaged digit rows", flush=True)
    if args.pair_screen:
        pair_screen(args, data, extra, started)
        return
    del data
    with patch.object(train, "fit_model", lambda *a: fit_model(*a, extra=extra)):
        experiment.run(args.data, "digit_damage", "Staff-like damage for the digit specialist", args.shuffle)


if __name__ == "__main__":
    main()
