"""Run an experiment through the frozen harness without opening locked photos."""

import argparse
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from pipeline.images import decode_image
from research import baseline_newfolds as baseline

RESULTS = baseline.HERE / "results"
FOLDS = baseline.HERE / "splits" / "folds.json"


def frozen_shuffles():
    return json.loads(FOLDS.read_text(encoding="utf-8"))["shuffles"]


def fold_photos(data, labels=range(5)):
    """Read only track IDs listed in the frozen folds, in the harness's original order."""
    shuffles = frozen_shuffles()
    tracks = set(shuffles[0]["fold_of_track"])
    assert all(set(sh["fold_of_track"]) == tracks for sh in shuffles)
    paths = sorted(p for label in labels for p in (Path(data) / str(label)).glob("*.png"))
    for path in paths:
        label = int(path.parent.name)
        group = f"{label}_{path.stem.split('_')[1]}"
        if group in tracks:
            image = decode_image(path.read_bytes())
            assert image is not None, path
            yield image, label, group, path.name


def load_fold_photos(data, labels=range(5)):
    images, y, groups, names = zip(*fold_photos(data, labels))
    return list(images), np.array(y), np.array(groups), list(names)


def arguments(description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--data", required=True)
    parser.add_argument("--shuffle", type=int, choices=[sh["seed"] for sh in frozen_shuffles()])
    return parser


def run(data, name, title, shuffle=None):
    """Use baseline.main for evaluation and output, with optional one-shuffle screening."""
    suffix = "" if shuffle is None else f"_s{shuffle}"
    out = RESULTS / f"newfolds_{name}{suffix}.json"
    if any(p.exists() for p in (out, out.with_suffix(".md"))):
        raise FileExistsError(out)

    def loads(source):
        result = json.loads(source)
        if shuffle is not None and "shuffles" in result:
            result["shuffles"] = [sh for sh in result["shuffles"] if sh["seed"] == shuffle]
        return result

    with (
        patch.object(baseline, "load_training_set", load_fold_photos),
        patch.object(baseline, "json", SimpleNamespace(loads=loads, dumps=json.dumps)),
        patch.object(sys, "argv", [sys.argv[0], "--data", data, "--out", str(out)]),
    ):
        baseline.main()

    report = json.loads(out.read_text(encoding="utf-8"))
    report["protocol"] = title + "; frozen folds via research.baseline_newfolds"
    out.write_text(json.dumps(report, indent=1), encoding="utf-8")
    md = out.with_suffix(".md")
    lines = md.read_text(encoding="utf-8").splitlines()
    lines[0] = f"# {title}"
    lines[2] = (f"{len(report['shuffles'])} frozen shuffle(s), 5 folds each, 185 signs and "
                "5,550 photos. Evaluation via `research/baseline_newfolds.py`.")
    md.write_text("\n".join(lines) + "\n", encoding="utf-8")
