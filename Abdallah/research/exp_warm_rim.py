"""Add a yellow cue to the existing red HOG channel and ring locator."""

import json
import time
from unittest.mock import patch

import cv2
import numpy as np

from pipeline import features
from pipeline.images import prepare_sign, redness
from research import fold_experiment as experiment, locate

YELLOW_TRACKS = {"0_00005", "1_00024", "1_00036", "1_00069", "1_00073"}


def warmth(bgr):
    """Retain the red response and add red-plus-green chroma above blue."""
    b, g, r = cv2.split(bgr.astype(np.float32))
    yellow = np.minimum(r, g) - b - 2.0 * np.maximum(g - r, 0.0) - 4.0
    yellow *= 3.0 / (r + g + b + 10.0)
    yellow = (np.clip(yellow, 0.0, 1.0) * 255).astype(np.uint8)
    return np.maximum(redness(bgr), yellow)


def comparison_sheet(examples):
    width, cell, row_height = 410, 106, 115
    sheet = np.full((45 + row_height * len(examples), width, 3), 245, np.uint8)

    def label(value, x, y):
        cv2.putText(sheet, value, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (34, 34, 34), 1, cv2.LINE_AA)

    for x, value in zip((98, 204, 310), ("Photo crop", "Redness", "Warmth")):
        label(value, x, 30)
    for i, (name, sign, old, new) in enumerate(sorted(examples)):
        top = 45 + i * row_height
        label(name, 8, top + 52)
        for j, panel in enumerate((sign, cv2.cvtColor(old, cv2.COLOR_GRAY2BGR), cv2.cvtColor(new, cv2.COLOR_GRAY2BGR))):
            x = 96 + j * cell
            sheet[top:top + 94, x:x + 94] = cv2.resize(panel, (94, 94), interpolation=cv2.INTER_NEAREST)
    return sheet


def diagnostics(data, cue=warmth, stem="warm"):
    started = time.monotonic()
    out = experiment.RESULTS / "yellow_and_2030"
    out.mkdir(exist_ok=True)
    report_path, sheet_path = out / f"{stem}_diagnostics.json", out / f"{stem}_map.png"
    if report_path.exists() or sheet_path.exists():
        raise FileExistsError(report_path)

    fires = {"redness": [], "warmth": []}
    examples, groups, photo_count, blue = [], {}, 0, []
    sample_tracks = YELLOW_TRACKS | {"1_00000", "2_00000", "3_00000", "4_00000"}
    for image, label, group, name in experiment.fold_photos(data):
        photo_count += 1
        pos = locate.locate(image)
        if pos["fire"]:
            fires["redness"].append(name)
        with patch.object(locate, "redness", cue):
            if locate.locate(image)["fire"]:
                fires["warmth"].append(name)
        sign = prepare_sign(image, 48)
        old, new = redness(sign), cue(sign)
        if label == 4:
            blue.append((old.mean(), new.mean()))
        if group in YELLOW_TRACKS:
            # Central crop excludes much of the outer ring. Use the best fitted ring
            # from the old map on the whole photo to compare identical pixel locations.
            if group not in groups:
                groups[group] = []
            yy, xx = np.ogrid[:image.shape[0], :image.shape[1]]
            distance = np.hypot(yy - pos["cy"], xx - pos["cx"]) / pos["r"]
            rim = (distance >= .75) & (distance <= 1.05)
            groups[group].append((redness(image)[rim].mean(), cue(image)[rim].mean()))
        if group in sample_tracks and int(name.split("_")[-1][:-4]) == 15:
            examples.append((group, sign, old, new))

    assert photo_count == 5550 and groups.keys() == YELLOW_TRACKS
    assert cv2.imwrite(str(sheet_path), comparison_sheet(examples))
    report = {
        "photos": photo_count, "gate_fires": fires,
        "listed_rim_tracks": {group: {"photos": len(values), "old_new_mean": np.mean(values, axis=0).tolist()}
                              for group, values in sorted(groups.items())},
        "straight_crop_old_new_mean": np.mean(blue, axis=0).tolist(),
        "sheet_tracks": sorted(row[0] for row in examples),
        "elapsed_seconds": time.monotonic() - started,
    }
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


def main():
    parser = experiment.arguments(__doc__)
    parser.add_argument("--diagnostics", action="store_true")
    args = parser.parse_args()
    if args.diagnostics:
        diagnostics(args.data)
        return
    with patch.object(features, "redness", warmth), patch.object(locate, "redness", warmth):
        experiment.run(args.data, "warm_rim", "Warm rim colour map", args.shuffle)


if __name__ == "__main__":
    main()
