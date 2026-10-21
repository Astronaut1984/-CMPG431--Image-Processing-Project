"""
error_gallery.py — contact sheet of the images a configuration still gets wrong
(out-of-fold predictions saved by evaluate.score), for failure analysis.

    python -m research.error_gallery --data "<Training Set>" --result research/results/confirm3.json \
        --config "P3 final" --seed 0 --out Docs/img/errors.jpg        (from Abdallah/)

Each tile: the original image, caption "true>pred" and the track id.
"""

import argparse
import json
import pathlib

import cv2
import numpy as np

from pipeline.data import load_training_set

NAMES = {0: "20", 1: "30", 2: "trk", 3: "pri", 4: "ahd"}          # short: fits under a 96 px tile


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--result", required=True)
    ap.add_argument("--config", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tile", type=int, default=96)
    ap.add_argument("--cols", type=int, default=10)
    args = ap.parse_args()

    images, y, g, _ = load_training_set(args.data)
    pred = np.array(json.loads(pathlib.Path(args.result).read_text())[args.config]["pred_per_seed"][args.seed])
    wrong = np.flatnonzero(pred != y)
    wrong = wrong[np.lexsort((g[wrong], pred[wrong], y[wrong]))]        # group by true class, then error
    T, cap = args.tile, 22
    tiles = []
    for i in wrong:
        t = np.full((T + cap, T, 3), 255, np.uint8)
        t[:T] = cv2.resize(images[i], (T, T), interpolation=cv2.INTER_AREA)
        cv2.putText(t, f"{NAMES[y[i]]}>{NAMES[pred[i]]}", (3, T + 15), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 180), 1, cv2.LINE_AA)
        cv2.putText(t, g[i].split("_")[1][-3:], (T - 26, T + 15), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (90, 90, 90), 1, cv2.LINE_AA)
        tiles.append(cv2.copyMakeBorder(t, 2, 2, 2, 2, cv2.BORDER_CONSTANT, value=(255, 255, 255)))
    while len(tiles) % args.cols:
        tiles.append(np.full_like(tiles[0], 255))
    sheet = np.vstack([np.hstack(tiles[r:r + args.cols]) for r in range(0, len(tiles), args.cols)])
    cv2.imwrite(args.out, sheet, [cv2.IMWRITE_JPEG_QUALITY, 85])
    print(f"{len(wrong)} errors -> {args.out}")


if __name__ == "__main__":
    main()
