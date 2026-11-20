"""Strengthen the orange cue with a warm-colour opponent map."""

from unittest.mock import patch

import cv2
import numpy as np

from pipeline import features
from pipeline.images import redness
from research import exp_warm_rim, fold_experiment as experiment, locate


def warmth(bgr):
    """Boost red-orange-yellow while suppressing colours on the green side of yellow."""
    b, g, r = cv2.split(bgr.astype(np.float32))
    warm = r - b - .45 * np.maximum(r - g, 0.0) - 3.0 * np.maximum(g - r, 0.0) - 4.0
    warm *= 3.0 / (r + g + b + 10.0)
    return np.maximum(redness(bgr), (np.clip(warm, 0.0, 1.0) * 255).astype(np.uint8))


def main():
    parser = experiment.arguments(__doc__)
    parser.add_argument("--diagnostics", action="store_true")
    args = parser.parse_args()
    if args.diagnostics:
        exp_warm_rim.diagnostics(args.data, warmth, stem="opponent")
        return
    with patch.object(features, "redness", warmth), patch.object(locate, "redness", warmth):
        experiment.run(args.data, "warm_opponent", "Warm opponent colour map", args.shuffle)


if __name__ == "__main__":
    main()
